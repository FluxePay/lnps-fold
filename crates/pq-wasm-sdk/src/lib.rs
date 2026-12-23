//! `pq-wasm-sdk`: Browser WebWorker + IndexedDB WASM SDK for Fluxe PQ client proof generation.
//!
//! Exports:
//! - `init_matrix_cache(seed_32b)` / `init_matrix_cache_v3(seed_32b)`: Expands public Ajtai matrices
//!   (`A_1, A_0, A_ring, delta`) via `SHAKE256` XOF and persists verification fingerprints to
//!   `IndexedDB`, keeping the live instance in WASM memory.
//! - `prove_shielded_tx` / `prove_shielded_tx_v3`: Non-blocking Promise API executing full
//!   2-in-2-out CCS + pure-$R_{p,256}^2$ 2-level fold + iterative transport
//!   + quantized commitment labels + 4-perm `SHAKE256` FS proof generation off the main thread.
//! - `verify_shielded_tx_sync` / `verify_shielded_tx_v3_sync`: Full non-stubbed verifiers.
//! - Heap telemetry (`wasm_current_heap_bytes`, `wasm_peak_heap_bytes`, `wasm_linear_memory_bytes`).
//! - Optional `wasm-threads` feature (`wasm-bindgen-rayon`, `default = []`).

use js_sys::{Array, ArrayBuffer, Object, Promise, Reflect, Uint8Array};
use pq_lnps_zk::v2::{ClientPublicParamsV2, prove_client_proof_v2, verify_client_proof_v2};
use pq_lnps_zk::v3::{ClientPublicParamsV3, prove_client_proof_v3, verify_client_proof_v3};
use pq_spend_circuit::SpendWitness;
use pq_wire::shake256::Shake256;
use pq_wire::v2::{ClientPqProofV2, PROTOCOL_VERSION_V2};
use pq_wire::v3::{ClientPqProofV3, PROTOCOL_VERSION_V3};
use pq_wire::{PUBLIC_INPUTS_BYTES, PublicInputs};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::{JsFuture, future_to_promise};

#[cfg(feature = "wasm-threads")]
pub use wasm_bindgen_rayon::init_thread_pool;

// ---------- Exact Heap Telemetry Allocator ----------

struct TrackingAllocator;

static CUR_HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let cur = CUR_HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            let mut peak = PEAK_HEAP_BYTES.load(Ordering::Relaxed);
            while cur > peak {
                match PEAK_HEAP_BYTES.compare_exchange_weak(
                    peak,
                    cur,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(actual) => peak = actual,
                }
            }
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CUR_HEAP_BYTES.fetch_sub(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                let delta = new_size - layout.size();
                let cur = CUR_HEAP_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
                let mut peak = PEAK_HEAP_BYTES.load(Ordering::Relaxed);
                while cur > peak {
                    match PEAK_HEAP_BYTES.compare_exchange_weak(
                        peak,
                        cur,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(actual) => peak = actual,
                    }
                }
            } else {
                CUR_HEAP_BYTES.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL_ALLOC: TrackingAllocator = TrackingAllocator;

#[wasm_bindgen]
pub fn wasm_current_heap_bytes() -> usize {
    CUR_HEAP_BYTES.load(Ordering::Relaxed)
}

#[wasm_bindgen]
pub fn wasm_peak_heap_bytes() -> usize {
    PEAK_HEAP_BYTES.load(Ordering::Relaxed)
}

#[wasm_bindgen]
pub fn wasm_reset_peak_heap() {
    let cur = CUR_HEAP_BYTES.load(Ordering::Relaxed);
    PEAK_HEAP_BYTES.store(cur, Ordering::Relaxed);
}

#[wasm_bindgen]
pub fn wasm_protocol_version() -> u8 {
    PROTOCOL_VERSION_V2
}

#[wasm_bindgen]
pub fn wasm_linear_memory_bytes() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::memory_size(0) * 65_536
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0
    }
}

// ---------- Cached Parameters & IndexedDB Persistence ----------

thread_local! {
    static PP_CACHE: RefCell<Option<ClientPublicParamsV2>> = const { RefCell::new(None) };
    static PP_CACHE_V3: RefCell<Option<ClientPublicParamsV3>> = const { RefCell::new(None) };
}

fn seed_to_hex(seed: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in seed {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn get_indexed_db_factory() -> Option<web_sys::IdbFactory> {
    let global = js_sys::global();
    let idb_val = Reflect::get(&global, &JsValue::from_str("indexedDB")).ok()?;
    if idb_val.is_undefined() || idb_val.is_null() {
        return None;
    }
    idb_val.dyn_into::<web_sys::IdbFactory>().ok()
}

fn await_idb_request(req: &web_sys::IdbRequest) -> Promise {
    let req_clone = req.clone();
    Promise::new(&mut |resolve, reject| {
        let on_ok_req = req_clone.clone();
        let on_ok = Closure::once(Box::new(move |_ev: web_sys::Event| {
            let val = on_ok_req.result().unwrap_or(JsValue::UNDEFINED);
            let _ = resolve.call1(&JsValue::NULL, &val);
        }) as Box<dyn FnOnce(web_sys::Event)>);

        let on_err_req = req_clone.clone();
        let on_err = Closure::once(Box::new(move |_ev: web_sys::Event| {
            let err = on_err_req
                .error()
                .ok()
                .flatten()
                .map(JsValue::from)
                .unwrap_or_else(|| JsValue::from_str("IndexedDB request failed"));
            let _ = reject.call1(&JsValue::NULL, &err);
        }) as Box<dyn FnOnce(web_sys::Event)>);

        req_clone.set_onsuccess(Some(on_ok.as_ref().unchecked_ref()));
        req_clone.set_onerror(Some(on_err.as_ref().unchecked_ref()));
        on_ok.forget();
        on_err.forget();
    })
}

async fn open_matrix_db(factory: &web_sys::IdbFactory) -> Result<web_sys::IdbDatabase, JsValue> {
    let open_req = factory.open_with_u32("fluxe_pq_cache_v2", 1)?;
    let upgrade_req = open_req.clone();
    let on_upgrade = Closure::once(Box::new(move |_ev: web_sys::Event| {
        if let Ok(res) = upgrade_req.result() {
            if let Ok(db) = res.dyn_into::<web_sys::IdbDatabase>() {
                let _ = db.create_object_store("matrix_v2");
            }
        }
    }) as Box<dyn FnOnce(web_sys::Event)>);
    open_req.set_onupgradeneeded(Some(on_upgrade.as_ref().unchecked_ref()));
    on_upgrade.forget();

    let idb_req: web_sys::IdbRequest = open_req.unchecked_into();
    let db_js = JsFuture::from(await_idb_request(&idb_req)).await?;
    db_js
        .dyn_into::<web_sys::IdbDatabase>()
        .map_err(|_| JsValue::from_str("failed to open IdbDatabase"))
}

async fn idb_get_bytes(db: &web_sys::IdbDatabase, key: &str) -> Result<Option<Vec<u8>>, JsValue> {
    let tx = db.transaction_with_str_and_mode("matrix_v2", web_sys::IdbTransactionMode::Readonly)?;
    let store = tx.object_store("matrix_v2")?;
    let req = store.get(&JsValue::from_str(key))?;
    let res = JsFuture::from(await_idb_request(&req)).await?;
    if res.is_undefined() || res.is_null() {
        return Ok(None);
    }
    let arr = Uint8Array::new(&res);
    let mut out = vec![0u8; arr.length() as usize];
    arr.copy_to(&mut out);
    Ok(Some(out))
}

async fn idb_put_bytes(db: &web_sys::IdbDatabase, key: &str, data: &[u8]) -> Result<(), JsValue> {
    let tx =
        db.transaction_with_str_and_mode("matrix_v2", web_sys::IdbTransactionMode::Readwrite)?;
    let store = tx.object_store("matrix_v2")?;
    let arr = Uint8Array::from(data);
    let req = store.put_with_key(&arr.into(), &JsValue::from_str(key))?;
    let _ = JsFuture::from(await_idb_request(&req)).await?;
    Ok(())
}

/// Initialize & cache the deterministic Wave-2 public parameters from `seed_32b` (`SHAKE256` XOF),
/// persisting a metadata + verification fingerprint record in `IndexedDB` (`fluxe_pq_cache_v2`)
/// when `indexedDB` is present (browser or `fake-indexeddb` in Node).
#[wasm_bindgen]
pub fn init_matrix_cache(seed_32b: &[u8]) -> Promise {
    let seed_vec = seed_32b.to_vec();
    future_to_promise(async move {
        if seed_vec.len() != 32 {
            return Err(JsValue::from_str("seed_32b must be exactly 32 bytes"));
        }
        let seed: [u8; 32] = seed_vec.try_into().unwrap();
        let key = seed_to_hex(&seed);

        let already_loaded = PP_CACHE.with(|cell| {
            cell.borrow()
                .as_ref()
                .is_some_and(|pp| pp.seed_32b == seed)
        });

        let pp = if already_loaded {
            PP_CACHE.with(|cell| cell.borrow().clone().unwrap())
        } else {
            let built = ClientPublicParamsV2::from_seed(seed);
            PP_CACHE.with(|cell| {
                *cell.borrow_mut() = Some(built.clone());
            });
            built
        };

        // Persist compact XOF seed + A_ring / delta verification fingerprint into IndexedDB
        if let Some(factory) = get_indexed_db_factory() {
            if let Ok(db) = open_matrix_db(&factory).await {
                let existing = idb_get_bytes(&db, &key).await.ok().flatten();
                let mut fp_hasher = Shake256::new();
                fp_hasher.update(b"FLUXE-PQ-IDB-FP-V2");
                fp_hasher.update(&seed);
                for v in pp.a_ring.a_base.iter().take(64) {
                    fp_hasher.update(&v.to_u64().to_le_bytes());
                }
                for v in pp.delta[0].coeffs.iter().take(16) {
                    fp_hasher.update(&v.to_u64().to_le_bytes());
                }
                let mut fingerprint = [0u8; 32];
                fp_hasher.finalize_xof().read(&mut fingerprint);
                let expected_blob: Vec<u8> = [seed.as_slice(), fingerprint.as_slice()].concat();
                if existing.as_deref() != Some(expected_blob.as_slice()) {
                    let _ = idb_put_bytes(&db, &key, &expected_blob).await;
                }
                db.close();
            }
        }

        Ok(JsValue::from_str(&key))
    })
}

/// Synchronous proving entrypoint (used both directly by a dedicated WebWorker and inside Node/tests).
#[wasm_bindgen]
pub fn prove_shielded_tx_sync(
    witness_json: &str,
    pub_inputs_bytes: &[u8],
    rng_seed: &[u8],
) -> Result<Uint8Array, JsValue> {
    if pub_inputs_bytes.len() != PUBLIC_INPUTS_BYTES {
        return Err(JsValue::from_str("pub_inputs_bytes must be 168 bytes"));
    }
    if rng_seed.len() != 32 {
        return Err(JsValue::from_str("rng_seed must be 32 bytes"));
    }
    let witness: SpendWitness = serde_json::from_str(witness_json)
        .map_err(|e| JsValue::from_str(&format!("invalid witness json: {e}")))?;
    let pub_inputs = PublicInputs::from_bytes(
        pub_inputs_bytes
            .try_into()
            .map_err(|_| JsValue::from_str("invalid pub_inputs length"))?,
    )
    .map_err(|e| JsValue::from_str(&format!("invalid pub_inputs: {e:?}")))?;
    let seed: [u8; 32] = rng_seed.try_into().unwrap();

    let proof = PP_CACHE.with(|cell| {
        let borrow = cell.borrow();
        let pp = borrow.as_ref().ok_or_else(|| {
            JsValue::from_str("matrix cache not initialized: call init_matrix_cache(seed) first")
        })?;
        prove_client_proof_v2(pp, &pub_inputs, &witness, &seed)
            .map_err(|e| JsValue::from_str(&format!("prove failed: {e:?}")))
    })?;

    let bytes = proof
        .to_bytes()
        .map_err(|e| JsValue::from_str(&format!("proof serialization failed: {e:?}")))?;
    Ok(Uint8Array::from(bytes.as_slice()))
}

/// Synchronous proof verification entrypoint (uses cached `ClientPublicParamsV2`).
#[wasm_bindgen]
pub fn verify_shielded_tx_sync(
    pub_inputs_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<bool, JsValue> {
    if pub_inputs_bytes.len() != PUBLIC_INPUTS_BYTES {
        return Err(JsValue::from_str("pub_inputs_bytes must be 168 bytes"));
    }
    let pub_inputs = PublicInputs::from_bytes(pub_inputs_bytes.try_into().unwrap())
        .map_err(|e| JsValue::from_str(&format!("invalid pub_inputs: {e:?}")))?;
    let proof = ClientPqProofV2::from_bytes(proof_bytes)
        .map_err(|e| JsValue::from_str(&format!("invalid proof encoding: {e:?}")))?;
    PP_CACHE.with(|cell| {
        let borrow = cell.borrow();
        let pp = borrow.as_ref().ok_or_else(|| {
            JsValue::from_str("matrix cache not initialized: call init_matrix_cache(seed) first")
        })?;
        match verify_client_proof_v2(&pub_inputs, &proof, pp) {
            Ok(()) => Ok(true),
            Err(_) => Ok(false),
        }
    })
}

/// Spawn a single dedicated WebWorker when running inside a Browser `Window` (offloading all proving
/// off the main UI thread), or run asynchronously via `Promise` when already inside a Worker or Node.
/// `worker_module_url` is optional (pass `undefined` / `null` outside browser `Window` or to use
/// `./pq_wasm_sdk.js`).
#[wasm_bindgen]
pub fn prove_shielded_tx(
    witness_json: String,
    pub_inputs_bytes: Vec<u8>,
    rng_seed: Vec<u8>,
    worker_module_url: Option<String>,
) -> Promise {
    // Check if running on browser Window with Worker support + explicit or default module URL
    let has_window_worker = web_sys::window().is_some()
        && Reflect::get(&js_sys::global(), &JsValue::from_str("Worker"))
            .map(|v| v.is_function())
            .unwrap_or(false);

    if has_window_worker {
        if let Some(mod_url) = worker_module_url {
            return spawn_single_worker_prove(witness_json, pub_inputs_bytes, rng_seed, mod_url);
        }
    }

    // Async Promise execution (inside DedicatedWorkerGlobalScope, Node.js, or headless test harness)
    future_to_promise(async move {
        let res = prove_shielded_tx_sync(&witness_json, &pub_inputs_bytes, &rng_seed)?;
        Ok(res.into())
    })
}

fn spawn_single_worker_prove(
    witness_json: String,
    pub_inputs_bytes: Vec<u8>,
    rng_seed: Vec<u8>,
    mod_url: String,
) -> Promise {
    let cache_seed = PP_CACHE.with(|cell| cell.borrow().as_ref().map(|pp| pp.seed_32b));
    let Some(seed_bytes) = cache_seed else {
        return Promise::reject(&JsValue::from_str(
            "matrix cache not initialized: call init_matrix_cache(seed) first",
        ));
    };

    Promise::new(&mut |resolve, reject| {
        let worker_script = format!(
            "import init, {{ init_matrix_cache, prove_shielded_tx_sync }} from {mod_url:?};
             self.onmessage = async (ev) => {{
               try {{
                 const {{ seed, witnessJson, pubBytes, rngSeed }} = ev.data;
                 await init();
                 await init_matrix_cache(seed);
                 const proof = prove_shielded_tx_sync(witnessJson, pubBytes, rngSeed);
                 self.postMessage({{ ok: true, proof }}, [proof.buffer]);
               }} catch (err) {{
                 self.postMessage({{ ok: false, error: String(err) }});
               }}
             }};"
        );

        let parts = Array::new();
        parts.push(&JsValue::from_str(&worker_script));
        let bag = web_sys::BlobPropertyBag::new();
        bag.set_type("application/javascript");
        let Ok(blob) = web_sys::Blob::new_with_str_sequence_and_options(&parts, &bag) else {
            let _ = reject.call1(&JsValue::NULL, &JsValue::from_str("Blob creation failed"));
            return;
        };
        let Ok(blob_url) = web_sys::Url::create_object_url_with_blob(&blob) else {
            let _ = reject.call1(&JsValue::NULL, &JsValue::from_str("ObjectURL creation failed"));
            return;
        };

        let opts = web_sys::WorkerOptions::new();
        opts.set_type(web_sys::WorkerType::Module);
        let Ok(worker) = web_sys::Worker::new_with_options(&blob_url, &opts) else {
            let _ = web_sys::Url::revoke_object_url(&blob_url);
            let _ = reject.call1(&JsValue::NULL, &JsValue::from_str("Worker creation failed"));
            return;
        };

        let worker_rc = Rc::new(worker);
        let w_msg = Rc::clone(&worker_rc);
        let blob_url_msg = blob_url.clone();
        let reject_msg = reject.clone();

        let on_message = Closure::once(Box::new(move |ev: web_sys::MessageEvent| {
            let data = ev.data();
            let ok = Reflect::get(&data, &JsValue::from_str("ok"))
                .ok()
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if ok {
                let proof_val = Reflect::get(&data, &JsValue::from_str("proof"))
                    .unwrap_or(JsValue::UNDEFINED);
                let _ = resolve.call1(&JsValue::NULL, &proof_val);
            } else {
                let err_val = Reflect::get(&data, &JsValue::from_str("error"))
                    .unwrap_or_else(|_| JsValue::from_str("worker prove failed"));
                let _ = reject_msg.call1(&JsValue::NULL, &err_val);
            }
            w_msg.terminate();
            let _ = web_sys::Url::revoke_object_url(&blob_url_msg);
        }) as Box<dyn FnOnce(web_sys::MessageEvent)>);

        let w_err = Rc::clone(&worker_rc);
        let blob_url_err = blob_url.clone();
        let on_error = Closure::once(Box::new(move |_ev: web_sys::Event| {
            let _ = reject.call1(&JsValue::NULL, &JsValue::from_str("WebWorker runtime error"));
            w_err.terminate();
            let _ = web_sys::Url::revoke_object_url(&blob_url_err);
        }) as Box<dyn FnOnce(web_sys::Event)>);

        worker_rc.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        worker_rc.set_onerror(Some(on_error.as_ref().unchecked_ref()));
        on_message.forget();
        on_error.forget();

        let msg = Object::new();
        let seed_u8 = Uint8Array::from(seed_bytes.as_slice());
        let pub_u8 = Uint8Array::from(pub_inputs_bytes.as_slice());
        let rng_u8 = Uint8Array::from(rng_seed.as_slice());
        let _ = Reflect::set(&msg, &JsValue::from_str("seed"), &seed_u8);
        let _ = Reflect::set(
            &msg,
            &JsValue::from_str("witnessJson"),
            &JsValue::from_str(&witness_json),
        );
        let _ = Reflect::set(&msg, &JsValue::from_str("pubBytes"), &pub_u8);
        let _ = Reflect::set(&msg, &JsValue::from_str("rngSeed"), &rng_u8);

        let transfers = Array::new();
        transfers.push(&ArrayBuffer::from(seed_u8.buffer()));
        transfers.push(&ArrayBuffer::from(pub_u8.buffer()));
        transfers.push(&ArrayBuffer::from(rng_u8.buffer()));
        let _ = worker_rc.post_message_with_transfer(&msg, &transfers);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pq_ring::Fp64;
    use pq_spend_circuit::{CircuitParams, MerklePath, NoteWitness};

    static HEAP_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn native_sdk_roundtrip_smoke() {
        let _guard = HEAP_TEST_LOCK.lock().unwrap();
        let seed = [0x42u8; 32];
        let pp = ClientPublicParamsV2::from_seed(seed);
        let cp = CircuitParams::from_seed(pp.circuit.seed_32b);
        let in0 = NoteWitness {
            value: 500,
            asset_id: 1,
            owner_pk: [0x11u8; 32],
            rho: [0x22u8; 32],
            r_cm: [0x33u8; 32],
        };
        let in1 = NoteWitness {
            value: 250,
            asset_id: 1,
            owner_pk: [0x44u8; 32],
            rho: [0x55u8; 32],
            r_cm: [0x66u8; 32],
        };
        let cm0 = cp.ajtai_note_commit(&in0);
        let cm1 = cp.ajtai_note_commit(&in1);
        let mut p0_s = [[Fp64::ZERO; 14]; 32];
        let mut p1_s = [[Fp64::ZERO; 14]; 32];
        let mut c0 = cm0;
        let mut c1 = cm1;
        for lvl in 0..31 {
            p0_s[lvl] = [Fp64::from_u64((lvl + 1) as u64); 14];
            p1_s[lvl] = [Fp64::from_u64((lvl + 40) as u64); 14];
            c0 = cp.ajtai_merkle_compress(&c0, &p0_s[lvl]);
            c1 = cp.ajtai_merkle_compress(&p1_s[lvl], &c1);
        }
        p0_s[31] = c1;
        p1_s[31] = c0;
        let wit = SpendWitness {
            in_notes: [in0, in1],
            out_notes: [
                NoteWitness {
                    value: 400,
                    asset_id: 1,
                    owner_pk: [0x77u8; 32],
                    rho: [0x88u8; 32],
                    r_cm: [0x99u8; 32],
                },
                NoteWitness {
                    value: 340,
                    asset_id: 1,
                    owner_pk: [0xAAu8; 32],
                    rho: [0xBBu8; 32],
                    r_cm: [0xCCu8; 32],
                },
            ],
            nk: [[0x01u8; 32], [0x02u8; 32]],
            merkle_paths: [
                MerklePath {
                    siblings: p0_s.to_vec(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_s.to_vec(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10,
        };
        let (pub_inputs, _) = wit.compute_public_inputs(&cp).unwrap();
        let wit_json = serde_json::to_string(&wit).unwrap();
        let _: SpendWitness = serde_json::from_str(&wit_json).unwrap();
        let proof = prove_client_proof_v2(&pp, &pub_inputs, &wit, &[0x99u8; 32]).unwrap();
        verify_client_proof_v2(&pub_inputs, &proof, &pp).unwrap();
    }

    #[test]
    fn native_sdk_v3_roundtrip_smoke_size_and_heap() {
        let _guard = HEAP_TEST_LOCK.lock().unwrap();
        let before = CUR_HEAP_BYTES.load(Ordering::Relaxed);
        PEAK_HEAP_BYTES.store(before, Ordering::Relaxed);
        let baseline = before;
        let seed = [0x42u8; 32];
        let pp = ClientPublicParamsV3::from_seed(seed);
        let cp = CircuitParams::from_seed(pp.circuit.seed_32b);
        let in0 = NoteWitness {
            value: 500,
            asset_id: 1,
            owner_pk: [0x11u8; 32],
            rho: [0x22u8; 32],
            r_cm: [0x33u8; 32],
        };
        let in1 = NoteWitness {
            value: 250,
            asset_id: 1,
            owner_pk: [0x44u8; 32],
            rho: [0x55u8; 32],
            r_cm: [0x66u8; 32],
        };
        let cm0 = cp.ajtai_note_commit(&in0);
        let cm1 = cp.ajtai_note_commit(&in1);
        let mut p0_s = [[Fp64::ZERO; 14]; 32];
        let mut p1_s = [[Fp64::ZERO; 14]; 32];
        let mut c0 = cm0;
        let mut c1 = cm1;
        for lvl in 0..31 {
            p0_s[lvl] = [Fp64::from_u64((lvl + 1) as u64); 14];
            p1_s[lvl] = [Fp64::from_u64((lvl + 40) as u64); 14];
            c0 = cp.ajtai_merkle_compress(&c0, &p0_s[lvl]);
            c1 = cp.ajtai_merkle_compress(&p1_s[lvl], &c1);
        }
        p0_s[31] = c1;
        p1_s[31] = c0;
        let wit = SpendWitness {
            in_notes: [in0, in1],
            out_notes: [
                NoteWitness {
                    value: 400,
                    asset_id: 1,
                    owner_pk: [0x77u8; 32],
                    rho: [0x88u8; 32],
                    r_cm: [0x99u8; 32],
                },
                NoteWitness {
                    value: 340,
                    asset_id: 1,
                    owner_pk: [0xAAu8; 32],
                    rho: [0xBBu8; 32],
                    r_cm: [0xCCu8; 32],
                },
            ],
            nk: [[0x01u8; 32], [0x02u8; 32]],
            merkle_paths: [
                MerklePath {
                    siblings: p0_s.to_vec(),
                    dir_bits: [0u8; 32],
                },
                MerklePath {
                    siblings: p1_s.to_vec(),
                    dir_bits: [1u8; 32],
                },
            ],
            fee: 10,
        };
        let (pub_inputs, _) = wit.compute_public_inputs(&cp).unwrap();
        let proof = prove_client_proof_v3(&pp, &pub_inputs, &wit, &[0x99u8; 32]).unwrap();
        let bytes = proof.to_bytes().unwrap();
        let decoded = ClientPqProofV3::from_bytes(&bytes).unwrap();
        verify_client_proof_v3(&pub_inputs, &decoded, &pp).unwrap();

        let peak = PEAK_HEAP_BYTES.load(Ordering::Relaxed);
        let after = CUR_HEAP_BYTES.load(Ordering::Relaxed);
        eprintln!(
            "V3 SDK proof size={} B ({:.2} KiB), heap before={} after={} peak={} (baseline={})",
            bytes.len(),
            (bytes.len() as f64) / 1024.0,
            before,
            after,
            peak,
            baseline
        );
        assert!(bytes.len() < 68_000, "unexpected large V3 proof: {} B", bytes.len());
        assert!(peak <= 16 * 1024 * 1024, "peak heap exceeded 16 MiB: {} B", peak);
    }
}

#[wasm_bindgen]
pub fn wasm_protocol_version_v3() -> u8 {
    PROTOCOL_VERSION_V3
}

/// Initialize/cache Wave-3 client public parameters in WASM memory and persist fingerprint to IndexedDB.
#[wasm_bindgen]
pub fn init_matrix_cache_v3(seed_32b: &[u8]) -> Promise {
    let seed_vec = seed_32b.to_vec();
    future_to_promise(async move {
        if seed_vec.len() != 32 {
            return Err(JsValue::from_str("seed_32b must be exactly 32 bytes"));
        }
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&seed_vec);
        let key = seed_to_hex(&seed);

        let pp = PP_CACHE_V3.with(|cell| {
            let mut borrow = cell.borrow_mut();
            if let Some(existing) = borrow.as_ref() {
                if existing.seed_32b == seed {
                    return existing.clone();
                }
            }
            let built = ClientPublicParamsV3::from_seed(seed);
            *borrow = Some(built.clone());
            built
        });

        if let Some(factory) = get_indexed_db_factory() {
            if let Ok(db) = open_matrix_db(&factory).await {
                let idb_key = format!("v3_{key}");
                let existing = idb_get_bytes(&db, &idb_key).await.ok().flatten();
                let mut fp_hasher = Shake256::new();
                fp_hasher.update(b"FLUXE-PQ-IDB-FP-V3");
                fp_hasher.update(&seed);
                for v in pp.a_ring.a_base.iter().take(64) {
                    fp_hasher.update(&v.to_u64().to_le_bytes());
                }
                for v in pp.delta[0].coeffs.iter().take(16) {
                    fp_hasher.update(&v.to_u64().to_le_bytes());
                }
                let mut fingerprint = [0u8; 32];
                fp_hasher.finalize_xof().read(&mut fingerprint);
                let expected_blob: Vec<u8> = [seed.as_slice(), fingerprint.as_slice()].concat();
                if existing.as_deref() != Some(expected_blob.as_slice()) {
                    let _ = idb_put_bytes(&db, &idb_key, &expected_blob).await;
                }
                db.close();
            }
        }

        Ok(JsValue::from_str(&key))
    })
}

/// Synchronous Wave-3 proving entrypoint (`ClientPqProofV3`).
#[wasm_bindgen]
pub fn prove_shielded_tx_v3_sync(
    witness_json: &str,
    pub_inputs_bytes: &[u8],
    rng_seed: &[u8],
) -> Result<Uint8Array, JsValue> {
    if pub_inputs_bytes.len() != PUBLIC_INPUTS_BYTES {
        return Err(JsValue::from_str("pub_inputs_bytes must be 168 bytes"));
    }
    if rng_seed.len() != 32 {
        return Err(JsValue::from_str("rng_seed must be 32 bytes"));
    }
    let witness: SpendWitness = serde_json::from_str(witness_json)
        .map_err(|e| JsValue::from_str(&format!("invalid witness json: {e}")))?;
    let pub_inputs = PublicInputs::from_bytes(
        pub_inputs_bytes
            .try_into()
            .map_err(|_| JsValue::from_str("invalid pub_inputs length"))?,
    )
    .map_err(|e| JsValue::from_str(&format!("invalid pub_inputs: {e:?}")))?;
    let seed: [u8; 32] = rng_seed.try_into().unwrap();

    let proof = PP_CACHE_V3.with(|cell| {
        let borrow = cell.borrow();
        let pp = borrow.as_ref().ok_or_else(|| {
            JsValue::from_str(
                "v3 matrix cache not initialized: call init_matrix_cache_v3(seed) first",
            )
        })?;
        prove_client_proof_v3(pp, &pub_inputs, &witness, &seed)
            .map_err(|e| JsValue::from_str(&format!("prove v3 failed: {e:?}")))
    })?;

    let bytes = proof
        .to_bytes()
        .map_err(|e| JsValue::from_str(&format!("proof v3 serialization failed: {e:?}")))?;
    Ok(Uint8Array::from(bytes.as_slice()))
}

/// Synchronous Wave-3 verification entrypoint (`ClientPqProofV3`).
#[wasm_bindgen]
pub fn verify_shielded_tx_v3_sync(
    pub_inputs_bytes: &[u8],
    proof_bytes: &[u8],
) -> Result<bool, JsValue> {
    if pub_inputs_bytes.len() != PUBLIC_INPUTS_BYTES {
        return Err(JsValue::from_str("pub_inputs_bytes must be 168 bytes"));
    }
    let pub_inputs = PublicInputs::from_bytes(pub_inputs_bytes.try_into().unwrap())
        .map_err(|e| JsValue::from_str(&format!("invalid pub_inputs: {e:?}")))?;
    let proof = ClientPqProofV3::from_bytes(proof_bytes)
        .map_err(|e| JsValue::from_str(&format!("invalid v3 proof encoding: {e:?}")))?;
    PP_CACHE_V3.with(|cell| {
        let borrow = cell.borrow();
        let pp = borrow.as_ref().ok_or_else(|| {
            JsValue::from_str(
                "v3 matrix cache not initialized: call init_matrix_cache_v3(seed) first",
            )
        })?;
        match verify_client_proof_v3(&pub_inputs, &proof, pp) {
            Ok(()) => Ok(true),
            Err(_) => Ok(false),
        }
    })
}

/// Async Wave-3 proving Promise API (runs inside current Worker/Node context).
#[wasm_bindgen]
pub fn prove_shielded_tx_v3(
    witness_json: String,
    pub_inputs_bytes: Vec<u8>,
    rng_seed: Vec<u8>,
) -> Promise {
    future_to_promise(async move {
        let out = prove_shielded_tx_v3_sync(&witness_json, &pub_inputs_bytes, &rng_seed)?;
        Ok(out.into())
    })
}
