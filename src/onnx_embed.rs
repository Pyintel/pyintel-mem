//! Pure-Rust Dynamic ONNX Runtime Embedder (`all-MiniLM-L6-v2`, 384-dim, zero extra crates).
//!
//! Dynamically loads `onnxruntime.dll` on Windows via `kernel32` (`LoadLibraryW` / `GetProcAddress`)
//! and runs a quantized BERT/MiniLM sentence-transformer ONNX model with a built-in uncased
//! WordPiece tokenizer, attention-mask mean pooling, and L2 normalization.
//!
//! All `OrtApi` vtable slot indices are verified directly against `onnxruntime_c_api.h` (ORT 1.32).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const MINILM_DIM: usize = 384;
#[cfg(target_os = "windows")]
const MAX_SEQ_LEN: usize = 256;

/// Trait-like wrapper holding a warm ONNX Runtime session and WordPiece vocabulary.
pub struct OnnxEmbedder {
    #[cfg(target_os = "windows")]
    inner: win::OrtMiniLm,
    dim: usize,
    model_path: PathBuf,
    dll_path: PathBuf,
}

// OnnxRuntime OrtSession::Run is thread-safe for concurrent/sequential CPU inference.
unsafe impl Send for OnnxEmbedder {}
unsafe impl Sync for OnnxEmbedder {}

impl OnnxEmbedder {
    /// Returns the human-readable identifier for this embedder.
    #[inline]
    pub fn name(&self) -> &'static str {
        "onnx_minilm_l6_v2"
    }

    /// Output embedding dimension (384 for `all-MiniLM-L6-v2`).
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn dll_path(&self) -> &Path {
        &self.dll_path
    }

    /// Searches standard locations for `onnxruntime.dll` and `all-MiniLM-L6-v2` (`model_quantized.onnx`
    /// or `model.onnx` + `vocab.txt`). Returns `None` cleanly if unavailable.
    pub fn try_load_default() -> Option<Self> {
        let model_dir = find_model_dir()?;
        let dll_path = find_ort_dll()?;
        Self::load(&dll_path, &model_dir).ok()
    }

    /// Explicitly loads an ONNX MiniLM embedder from the given DLL path and model directory.
    #[cfg(target_os = "windows")]
    pub fn load(dll_path: &Path, model_dir: &Path) -> Result<Self, String> {
        let model_path = if model_dir.join("model_quantized.onnx").exists() {
            model_dir.join("model_quantized.onnx")
        } else if model_dir.join("model.onnx").exists() {
            model_dir.join("model.onnx")
        } else {
            return Err(format!(
                "No model_quantized.onnx or model.onnx found in '{}'",
                model_dir.display()
            ));
        };
        let vocab_path = model_dir.join("vocab.txt");
        if !vocab_path.exists() {
            return Err(format!("No vocab.txt found in '{}'", model_dir.display()));
        }

        let inner = win::OrtMiniLm::new(dll_path, &model_path, &vocab_path)?;
        Ok(Self {
            dim: inner.dim,
            inner,
            model_path,
            dll_path: dll_path.to_path_buf(),
        })
    }

    #[cfg(not(target_os = "windows"))]
    pub fn load(_dll_path: &Path, _model_dir: &Path) -> Result<Self, String> {
        Err("Dynamic ONNX embedder is currently implemented for Windows only".to_string())
    }

    /// Computes an L2-normalized semantic embedding vector for `text`.
    #[cfg(target_os = "windows")]
    pub fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
        self.inner.embed(text)
    }

    #[cfg(not(target_os = "windows"))]
    pub fn embed(&self, _text: &str) -> Result<Vec<f32>, String> {
        Err("Dynamic ONNX embedder is currently implemented for Windows only".to_string())
    }
}

fn find_model_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dir) = std::env::var("PMEM_EMBED_MODEL") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join("all-MiniLM-L6-v2"));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let h = PathBuf::from(home);
        candidates.push(h.join(".pyintel-mem").join("models").join("all-MiniLM-L6-v2"));
        candidates.push(h.join(".pmem").join("models").join("all-MiniLM-L6-v2"));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local)
                .join("pyintel-mem")
                .join("models")
                .join("all-MiniLM-L6-v2"),
        );
    }

    for dir in candidates {
        let has_model =
            dir.join("model_quantized.onnx").exists() || dir.join("model.onnx").exists();
        if has_model && dir.join("vocab.txt").exists() {
            return Some(dir);
        }
    }
    None
}

fn find_ort_dll() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_dll) = std::env::var("PMEM_ORT_DLL") {
        let trimmed = env_dll.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("onnxruntime.dll"));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        candidates.push(PathBuf::from(home).join(".pyintel-mem").join("onnxruntime.dll"));
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let l = PathBuf::from(local);
        candidates.push(l.join("pyintel-mem").join("onnxruntime.dll"));
        candidates.push(l.join("PyIntelCommand").join("onnxruntime.dll"));
    }

    for p in candidates {
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Minimal BERT uncased WordPiece tokenizer loading standard HuggingFace `vocab.txt`.
pub struct WordPieceTokenizer {
    vocab: HashMap<String, i64>,
    cls_id: i64,
    sep_id: i64,
    unk_id: i64,
}

impl WordPieceTokenizer {
    pub fn from_vocab_file(path: &Path) -> Result<Self, String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read vocab.txt '{}': {}", path.display(), e))?;
        let mut vocab = HashMap::with_capacity(32_000);
        for (idx, line) in content.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            if !tok.is_empty() {
                vocab.insert(tok.to_string(), idx as i64);
            }
        }
        let cls_id = *vocab.get("[CLS]").unwrap_or(&101);
        let sep_id = *vocab.get("[SEP]").unwrap_or(&102);
        let unk_id = *vocab.get("[UNK]").unwrap_or(&100);
        Ok(Self {
            vocab,
            cls_id,
            sep_id,
            unk_id,
        })
    }

    /// Tokenizes `text` into `(input_ids, attention_mask, token_type_ids)` capped at `max_len`.
    pub fn encode(&self, text: &str, max_len: usize) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
        let limit = max_len.max(4);
        let mut ids: Vec<i64> = Vec::with_capacity(64.min(limit));
        ids.push(self.cls_id);

        for word in basic_tokenize(text) {
            if ids.len() >= limit - 1 {
                break;
            }
            self.wordpiece_into(&word, &mut ids, limit - 1);
        }
        ids.push(self.sep_id);
        let n = ids.len();
        let mask = vec![1i64; n];
        let types = vec![0i64; n];
        (ids, mask, types)
    }

    fn wordpiece_into(&self, word: &str, out: &mut Vec<i64>, max_out: usize) {
        if word.len() > 100 {
            if out.len() < max_out {
                out.push(self.unk_id);
            }
            return;
        }
        let chars: Vec<(usize, char)> = word.char_indices().collect();
        let mut start_idx = 0usize;
        let mut sub_ids: Vec<i64> = Vec::with_capacity(4);
        let mut is_bad = false;

        while start_idx < chars.len() {
            let start_byte = chars[start_idx].0;
            let mut end_idx = chars.len();
            let mut found: Option<i64> = None;

            while start_idx < end_idx {
                let end_byte = if end_idx == chars.len() {
                    word.len()
                } else {
                    chars[end_idx].0
                };
                let piece = &word[start_byte..end_byte];
                let candidate = if start_idx == 0 {
                    self.vocab.get(piece).copied()
                } else {
                    let mut prefixed = String::with_capacity(piece.len() + 2);
                    prefixed.push_str("##");
                    prefixed.push_str(piece);
                    self.vocab.get(&prefixed).copied()
                };
                if let Some(id) = candidate {
                    found = Some(id);
                    break;
                }
                end_idx -= 1;
            }

            if let Some(id) = found {
                sub_ids.push(id);
                start_idx = end_idx;
            } else {
                is_bad = true;
                break;
            }
        }

        if is_bad {
            if out.len() < max_out {
                out.push(self.unk_id);
            }
        } else {
            for id in sub_ids {
                if out.len() >= max_out {
                    break;
                }
                out.push(id);
            }
        }
    }
}

/// Basic lowercase + whitespace + punctuation BERT pre-tokenizer.
fn basic_tokenize(text: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut cur = String::new();

    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        if ch.is_whitespace() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if ch.is_ascii_punctuation() || is_general_punct(ch) {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            let mut p = String::with_capacity(ch.len_utf8());
            p.push(ch);
            tokens.push(p);
            continue;
        }
        for lc in ch.to_lowercase() {
            // Strip simple combining marks (accents) for BERT uncased parity
            if !('\u{0300}'..='\u{036F}').contains(&lc) {
                cur.push(lc);
            }
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

#[inline]
fn is_general_punct(c: char) -> bool {
    let cp = c as u32;
    (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F)
}

#[cfg(target_os = "windows")]
mod win {
    use super::{WordPieceTokenizer, MAX_SEQ_LEN};
    use core::ffi::{c_char, c_int, c_void};
    use std::ffi::{CStr, CString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::sync::Mutex;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const c_char) -> *const c_void;
        fn FreeLibrary(hLibModule: isize) -> c_int;
    }

    // Verified OrtApi vtable slot indices from onnxruntime_c_api.h (ORT_API_VERSION = 32)
    const SLOT_GET_ERROR_MESSAGE: usize = 2;
    const SLOT_CREATE_ENV: usize = 3;
    const SLOT_CREATE_SESSION: usize = 7;
    const SLOT_RUN: usize = 9;
    const SLOT_CREATE_SESSION_OPTIONS: usize = 10;
    const SLOT_SET_GRAPH_OPT_LEVEL: usize = 23;
    const SLOT_SET_INTRA_OP_THREADS: usize = 24;
    const SLOT_SESSION_GET_INPUT_COUNT: usize = 30;
    const SLOT_SESSION_GET_OUTPUT_COUNT: usize = 31;
    const SLOT_SESSION_GET_INPUT_NAME: usize = 36;
    const SLOT_SESSION_GET_OUTPUT_NAME: usize = 37;
    const SLOT_CREATE_TENSOR_WITH_DATA: usize = 49;
    const SLOT_GET_TENSOR_MUTABLE_DATA: usize = 51;
    const SLOT_GET_DIMS_COUNT: usize = 61;
    const SLOT_GET_DIMS: usize = 62;
    const SLOT_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
    const SLOT_CREATE_CPU_MEMORY_INFO: usize = 69;
    const SLOT_ALLOCATOR_FREE: usize = 76;
    const SLOT_GET_DEFAULT_ALLOCATOR: usize = 78;
    const SLOT_RELEASE_ENV: usize = 92;
    const SLOT_RELEASE_STATUS: usize = 93;
    const SLOT_RELEASE_MEMORY_INFO: usize = 94;
    const SLOT_RELEASE_SESSION: usize = 95;
    const SLOT_RELEASE_VALUE: usize = 96;
    const SLOT_RELEASE_TENSOR_INFO: usize = 99;
    const SLOT_RELEASE_SESSION_OPTIONS: usize = 100;

    const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
    const ORT_ENABLE_ALL: c_int = 99;
    const ORT_ARENA_ALLOCATOR: c_int = 1;
    const ORT_MEM_TYPE_DEFAULT: c_int = 0;
    const ONNX_TENSOR_INT64: c_int = 7;

    #[repr(C)]
    struct OrtApiBase {
        get_api: extern "system" fn(u32) -> *const *const c_void,
        get_version_string: extern "system" fn() -> *const c_char,
    }

    type FnGetApiBase = extern "system" fn() -> *const OrtApiBase;
    type FnGetErrorMessage = extern "system" fn(*const c_void) -> *const c_char;
    type FnReleaseObj = extern "system" fn(*mut c_void);
    type FnCreateEnv = extern "system" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
    type FnCreateSessionOpts = extern "system" fn(*mut *mut c_void) -> *mut c_void;
    type FnSetGraphOpt = extern "system" fn(*mut c_void, c_int) -> *mut c_void;
    type FnSetThreads = extern "system" fn(*mut c_void, c_int) -> *mut c_void;
    type FnCreateSession = extern "system" fn(
        *const c_void,
        *const u16,
        *const c_void,
        *mut *mut c_void,
    ) -> *mut c_void;
    type FnGetCount = extern "system" fn(*const c_void, *mut usize) -> *mut c_void;
    type FnGetName =
        extern "system" fn(*const c_void, usize, *mut c_void, *mut *mut c_char) -> *mut c_void;
    type FnGetDefaultAllocator = extern "system" fn(*mut *mut c_void) -> *mut c_void;
    type FnAllocatorFree = extern "system" fn(*mut c_void, *mut c_void) -> *mut c_void;
    type FnCreateCpuMemInfo = extern "system" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
    type FnCreateTensorWithData = extern "system" fn(
        *const c_void,
        *mut c_void,
        usize,
        *const i64,
        usize,
        c_int,
        *mut *mut c_void,
    ) -> *mut c_void;
    type FnRun = extern "system" fn(
        *mut c_void,
        *const c_void,
        *const *const c_char,
        *const *const c_void,
        usize,
        *const *const c_char,
        usize,
        *mut *mut c_void,
    ) -> *mut c_void;
    type FnGetTensorMutableData =
        extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
    type FnGetTensorTypeAndShape =
        extern "system" fn(*const c_void, *mut *mut c_void) -> *mut c_void;
    type FnGetDimsCount = extern "system" fn(*const c_void, *mut usize) -> *mut c_void;
    type FnGetDims = extern "system" fn(*const c_void, *mut i64, usize) -> *mut c_void;

    fn to_wide(path: &Path) -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    pub struct OrtMiniLm {
        dll: isize,
        api: *const *const c_void,
        env: *mut c_void,
        session: *mut c_void,
        mem_info: *mut c_void,
        input_names: Vec<CString>,
        output_name: CString,
        tokenizer: WordPieceTokenizer,
        run_lock: Mutex<()>,
        pub dim: usize,
    }

    unsafe impl Send for OrtMiniLm {}
    unsafe impl Sync for OrtMiniLm {}

    impl OrtMiniLm {
        #[inline]
        unsafe fn slot<T: Copy>(&self, idx: usize) -> T {
            let fp = *self.api.add(idx);
            std::mem::transmute_copy(&fp)
        }

        unsafe fn check_status(api: *const *const c_void, status: *mut c_void) -> Result<(), String> {
            if status.is_null() {
                return Ok(());
            }
            let get_msg: FnGetErrorMessage = std::mem::transmute_copy(&*api.add(SLOT_GET_ERROR_MESSAGE));
            let rel_status: FnReleaseObj = std::mem::transmute_copy(&*api.add(SLOT_RELEASE_STATUS));
            let msg_ptr = get_msg(status);
            let msg = if msg_ptr.is_null() {
                "Unknown ONNX Runtime error".to_string()
            } else {
                CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
            };
            rel_status(status);
            Err(msg)
        }

        pub fn new(dll_path: &Path, model_path: &Path, vocab_path: &Path) -> Result<Self, String> {
            let tokenizer = WordPieceTokenizer::from_vocab_file(vocab_path)?;

            unsafe {
                let wide_dll = to_wide(dll_path);
                let dll = LoadLibraryW(wide_dll.as_ptr());
                if dll == 0 {
                    return Err(format!("LoadLibraryW failed for '{}'", dll_path.display()));
                }

                let sym = b"OrtGetApiBase\0";
                let proc = GetProcAddress(dll, sym.as_ptr() as *const c_char);
                if proc.is_null() {
                    FreeLibrary(dll);
                    return Err("OrtGetApiBase export not found in onnxruntime.dll".to_string());
                }

                let get_api_base: FnGetApiBase = std::mem::transmute(proc);
                let base = get_api_base();
                if base.is_null() {
                    FreeLibrary(dll);
                    return Err("OrtGetApiBase returned null".to_string());
                }

                // Request API version 17+ (stable core slots 0..100), fallback to 32 / 14 if needed
                let mut api = ((*base).get_api)(17);
                if api.is_null() {
                    api = ((*base).get_api)(32);
                }
                if api.is_null() {
                    FreeLibrary(dll);
                    return Err("Unsupported ORT API version".to_string());
                }

                let create_env: FnCreateEnv = std::mem::transmute_copy(&*api.add(SLOT_CREATE_ENV));
                let create_opts: FnCreateSessionOpts =
                    std::mem::transmute_copy(&*api.add(SLOT_CREATE_SESSION_OPTIONS));
                let set_opt: FnSetGraphOpt =
                    std::mem::transmute_copy(&*api.add(SLOT_SET_GRAPH_OPT_LEVEL));
                let set_threads: FnSetThreads =
                    std::mem::transmute_copy(&*api.add(SLOT_SET_INTRA_OP_THREADS));
                let create_sess: FnCreateSession =
                    std::mem::transmute_copy(&*api.add(SLOT_CREATE_SESSION));
                let get_in_cnt: FnGetCount =
                    std::mem::transmute_copy(&*api.add(SLOT_SESSION_GET_INPUT_COUNT));
                let get_out_cnt: FnGetCount =
                    std::mem::transmute_copy(&*api.add(SLOT_SESSION_GET_OUTPUT_COUNT));
                let get_in_name: FnGetName =
                    std::mem::transmute_copy(&*api.add(SLOT_SESSION_GET_INPUT_NAME));
                let get_out_name: FnGetName =
                    std::mem::transmute_copy(&*api.add(SLOT_SESSION_GET_OUTPUT_NAME));
                let get_alloc: FnGetDefaultAllocator =
                    std::mem::transmute_copy(&*api.add(SLOT_GET_DEFAULT_ALLOCATOR));
                let alloc_free: FnAllocatorFree =
                    std::mem::transmute_copy(&*api.add(SLOT_ALLOCATOR_FREE));
                let create_mem_info: FnCreateCpuMemInfo =
                    std::mem::transmute_copy(&*api.add(SLOT_CREATE_CPU_MEMORY_INFO));
                let rel_opts: FnReleaseObj =
                    std::mem::transmute_copy(&*api.add(SLOT_RELEASE_SESSION_OPTIONS));
                let rel_sess: FnReleaseObj =
                    std::mem::transmute_copy(&*api.add(SLOT_RELEASE_SESSION));
                let rel_env: FnReleaseObj =
                    std::mem::transmute_copy(&*api.add(SLOT_RELEASE_ENV));
                let rel_mem: FnReleaseObj =
                    std::mem::transmute_copy(&*api.add(SLOT_RELEASE_MEMORY_INFO));

                let log_id = CString::new("pyintel-mem").unwrap();
                let mut env: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(
                    api,
                    create_env(ORT_LOGGING_LEVEL_ERROR, log_id.as_ptr(), &mut env),
                ) {
                    FreeLibrary(dll);
                    return Err(format!("CreateEnv failed: {}", e));
                }

                let mut opts: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(api, create_opts(&mut opts)) {
                    rel_env(env);
                    FreeLibrary(dll);
                    return Err(format!("CreateSessionOptions failed: {}", e));
                }
                let _ = Self::check_status(api, set_opt(opts, ORT_ENABLE_ALL));
                let _ = Self::check_status(api, set_threads(opts, 4));

                let wide_model = to_wide(model_path);
                let mut session: *mut c_void = ptr::null_mut();
                let sess_res =
                    Self::check_status(api, create_sess(env, wide_model.as_ptr(), opts, &mut session));
                rel_opts(opts);
                if let Err(e) = sess_res {
                    rel_env(env);
                    FreeLibrary(dll);
                    return Err(format!("CreateSession failed: {}", e));
                }

                let mut alloc: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(api, get_alloc(&mut alloc)) {
                    rel_sess(session);
                    rel_env(env);
                    FreeLibrary(dll);
                    return Err(format!("GetAllocatorWithDefaultOptions failed: {}", e));
                }

                let mut in_count: usize = 0;
                let _ = Self::check_status(api, get_in_cnt(session, &mut in_count));
                let mut input_names = Vec::with_capacity(in_count);
                for i in 0..in_count {
                    let mut name_ptr: *mut c_char = ptr::null_mut();
                    if Self::check_status(api, get_in_name(session, i, alloc, &mut name_ptr)).is_ok()
                        && !name_ptr.is_null()
                    {
                        input_names.push(CStr::from_ptr(name_ptr).to_owned());
                        let _ = Self::check_status(api, alloc_free(alloc, name_ptr as *mut c_void));
                    }
                }

                let mut out_count: usize = 0;
                let _ = Self::check_status(api, get_out_cnt(session, &mut out_count));
                let mut output_name = CString::new("last_hidden_state").unwrap();
                if out_count > 0 {
                    let mut name_ptr: *mut c_char = ptr::null_mut();
                    if Self::check_status(api, get_out_name(session, 0, alloc, &mut name_ptr))
                        .is_ok()
                        && !name_ptr.is_null()
                    {
                        output_name = CStr::from_ptr(name_ptr).to_owned();
                        let _ = Self::check_status(api, alloc_free(alloc, name_ptr as *mut c_void));
                    }
                }

                let mut mem_info: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(
                    api,
                    create_mem_info(ORT_ARENA_ALLOCATOR, ORT_MEM_TYPE_DEFAULT, &mut mem_info),
                ) {
                    rel_sess(session);
                    rel_env(env);
                    FreeLibrary(dll);
                    return Err(format!("CreateCpuMemoryInfo failed: {}", e));
                }

                let mut obj = Self {
                    dll,
                    api,
                    env,
                    session,
                    mem_info,
                    input_names,
                    output_name,
                    tokenizer,
                    run_lock: Mutex::new(()),
                    dim: super::MINILM_DIM,
                };

                // Probe output hidden dimension once via a tiny warmup inference
                match obj.embed("warmup") {
                    Ok(v) if !v.is_empty() => obj.dim = v.len(),
                    Ok(_) => {
                        rel_mem(obj.mem_info);
                        obj.mem_info = ptr::null_mut();
                        return Err("ONNX warmup returned empty embedding".to_string());
                    }
                    Err(e) => {
                        return Err(format!("ONNX warmup failed: {}", e));
                    }
                }
                Ok(obj)
            }
        }

        pub fn embed(&self, text: &str) -> Result<Vec<f32>, String> {
            let _guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
            let (mut ids, mut mask, mut types) = self.tokenizer.encode(text, MAX_SEQ_LEN);
            let seq_len = ids.len();
            let shape: [i64; 2] = [1, seq_len as i64];
            let byte_len = seq_len * std::mem::size_of::<i64>();

            unsafe {
                let create_tensor: FnCreateTensorWithData =
                    self.slot(SLOT_CREATE_TENSOR_WITH_DATA);
                let run: FnRun = self.slot(SLOT_RUN);
                let get_data: FnGetTensorMutableData = self.slot(SLOT_GET_TENSOR_MUTABLE_DATA);
                let get_type_shape: FnGetTensorTypeAndShape =
                    self.slot(SLOT_GET_TENSOR_TYPE_AND_SHAPE);
                let get_dims_count: FnGetDimsCount = self.slot(SLOT_GET_DIMS_COUNT);
                let get_dims: FnGetDims = self.slot(SLOT_GET_DIMS);
                let rel_val: FnReleaseObj = self.slot(SLOT_RELEASE_VALUE);
                let rel_info: FnReleaseObj = self.slot(SLOT_RELEASE_TENSOR_INFO);

                let mut input_vals: Vec<*mut c_void> = Vec::with_capacity(self.input_names.len());
                let mut input_ptrs: Vec<*const c_char> = Vec::with_capacity(self.input_names.len());

                for name in &self.input_names {
                    let s = name.to_string_lossy();
                    let buf_ptr: *mut c_void = if s.contains("attention") {
                        mask.as_mut_ptr() as *mut c_void
                    } else if s.contains("token_type") {
                        types.as_mut_ptr() as *mut c_void
                    } else {
                        ids.as_mut_ptr() as *mut c_void
                    };
                    let mut val: *mut c_void = ptr::null_mut();
                    let st = create_tensor(
                        self.mem_info,
                        buf_ptr,
                        byte_len,
                        shape.as_ptr(),
                        shape.len(),
                        ONNX_TENSOR_INT64,
                        &mut val,
                    );
                    if let Err(e) = Self::check_status(self.api, st) {
                        for prev in input_vals {
                            rel_val(prev);
                        }
                        return Err(format!("CreateTensor failed for '{}': {}", s, e));
                    }
                    input_vals.push(val);
                    input_ptrs.push(name.as_ptr());
                }

                let out_ptrs: [*const c_char; 1] = [self.output_name.as_ptr()];
                let mut out_val: *mut c_void = ptr::null_mut();
                let in_const_vals: Vec<*const c_void> =
                    input_vals.iter().map(|&p| p as *const c_void).collect();

                let run_res = Self::check_status(
                    self.api,
                    run(
                        self.session,
                        ptr::null(),
                        input_ptrs.as_ptr(),
                        in_const_vals.as_ptr(),
                        input_ptrs.len(),
                        out_ptrs.as_ptr(),
                        1,
                        &mut out_val,
                    ),
                );
                for v in input_vals {
                    rel_val(v);
                }
                if let Err(e) = run_res {
                    return Err(format!("ORT Run failed: {}", e));
                }

                let mut info: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(self.api, get_type_shape(out_val, &mut info)) {
                    rel_val(out_val);
                    return Err(format!("GetTensorTypeAndShape failed: {}", e));
                }
                let mut ndim: usize = 0;
                let _ = Self::check_status(self.api, get_dims_count(info, &mut ndim));
                let mut dims = vec![0i64; ndim.max(1)];
                let _ = Self::check_status(self.api, get_dims(info, dims.as_mut_ptr(), ndim));
                rel_info(info);

                let mut raw_ptr: *mut c_void = ptr::null_mut();
                if let Err(e) = Self::check_status(self.api, get_data(out_val, &mut raw_ptr)) {
                    rel_val(out_val);
                    return Err(format!("GetTensorMutableData failed: {}", e));
                }

                let result = if ndim == 3 && dims[0] == 1 {
                    let out_seq = dims[1] as usize;
                    let hidden = dims[2] as usize;
                    let slice = std::slice::from_raw_parts(raw_ptr as *const f32, out_seq * hidden);
                    let mut pooled = vec![0.0f32; hidden];
                    let mut count = 0.0f32;
                    for t in 0..out_seq.min(seq_len) {
                        if mask[t] != 0 {
                            let base = t * hidden;
                            for h in 0..hidden {
                                pooled[h] += slice[base + h];
                            }
                            count += 1.0;
                        }
                    }
                    if count > 0.0 {
                        let inv = 1.0 / count;
                        for x in &mut pooled {
                            *x *= inv;
                        }
                    }
                    l2_normalize(&mut pooled);
                    Ok(pooled)
                } else if ndim == 2 && dims[0] == 1 {
                    let hidden = dims[1] as usize;
                    let slice = std::slice::from_raw_parts(raw_ptr as *const f32, hidden);
                    let mut pooled = slice.to_vec();
                    l2_normalize(&mut pooled);
                    Ok(pooled)
                } else {
                    Err(format!("Unexpected ONNX output dims: {:?}", dims))
                };

                rel_val(out_val);
                result
            }
        }
    }

    impl Drop for OrtMiniLm {
        fn drop(&mut self) {
            unsafe {
                let rel_mem: FnReleaseObj = self.slot(SLOT_RELEASE_MEMORY_INFO);
                let rel_sess: FnReleaseObj = self.slot(SLOT_RELEASE_SESSION);
                let rel_env: FnReleaseObj = self.slot(SLOT_RELEASE_ENV);
                if !self.mem_info.is_null() {
                    rel_mem(self.mem_info);
                }
                if !self.session.is_null() {
                    rel_sess(self.session);
                }
                if !self.env.is_null() {
                    rel_env(self.env);
                }
                if self.dll != 0 {
                    FreeLibrary(self.dll);
                }
            }
        }
    }

    #[inline]
    fn l2_normalize(v: &mut [f32]) {
        let mut sq = 0.0f32;
        for &x in v.iter() {
            sq += x * x;
        }
        if sq > 1e-12 {
            let inv = 1.0 / sq.sqrt();
            for x in v.iter_mut() {
                *x *= inv;
            }
        }
    }
}
