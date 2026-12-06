//! Parallel packing helpers for exlr8 block and fp8-row matrices.

use super::experts::{self, Forms, Proj, Widths};
use super::format::{Xxh64, coded};
use super::qheal::View;
use crate::file::{Error, File, Shards};
use crate::offer::{Offer, narrow};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tessera_engine::trellis::{self, Codebook};
use tessera_engine::{E4M3, Reads};

/// Maximum bytes buffered per batched checksum verification read.
pub(crate) const VERIFY_CHUNK_BYTES: usize = 4 << 20;

/// Lookup table for all 256 E4M3 byte values.
pub(crate) fn e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|b| f32::from(E4M3(b as u8))))
}

/// Packs rows `first..first + count` of block scales and codes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_blocks(
    scales: &[u8],
    codes: &[u8],
    out_total: usize,
    groups: usize,
    scale_bytes: usize,
    code_bytes: usize,
    grouped: bool,
    (first, count): (usize, usize),
) -> Vec<u8> {
    let blk = scale_bytes + code_bytes;
    let row_bytes = groups * blk;
    let mut out = vec![0u8; count * row_bytes];
    let pack = |row_off: usize, dst: &mut [u8]| {
        for (ri, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
            let o = first + row_off + ri;
            for (g, slot) in dst_row.chunks_exact_mut(blk).enumerate() {
                let at = match grouped {
                    true => (g / 4 * out_total + o) * 4 + g % 4,
                    false => o * groups + g,
                };
                let (s_dst, c_dst) = slot.split_at_mut(scale_bytes);
                s_dst.copy_from_slice(&scales[at * scale_bytes..(at + 1) * scale_bytes]);
                c_dst.copy_from_slice(&codes[at * code_bytes..(at + 1) * code_bytes]);
            }
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(count);
    if threads <= 1 || count * groups < 4_096 {
        pack(0, &mut out);
    } else {
        let per = count.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut rest = out.as_mut_slice();
            let mut row_off = 0usize;
            while !rest.is_empty() {
                let take = per.min(rest.len() / row_bytes);
                let (head, tail) = rest.split_at_mut(take * row_bytes);
                rest = tail;
                let start = row_off;
                row_off += take;
                scope.spawn(move || pack(start, head));
            }
        });
    }
    out
}

/// Converts fp8-row rows in parallel.
fn fp8_row_map(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    (first, count): (usize, usize),
    row_bytes: usize,
    convert: impl Fn(&[u8], &[u8], &mut [u8]) + Sync,
) -> Result<Vec<u8>, Error> {
    if first + count > out_total {
        return Err(Error::DType(format!("{name}: {count} rows of {out_total}")));
    }
    if count == 0 || inp == 0 {
        return Ok(Vec::new());
    }
    let codes = f.bytes_at(
        &format!("{name}.fp8"),
        (first * inp) as u64,
        Some((count * inp) as u64),
    )?;
    let scales = f.bytes_at(
        &format!("{name}.scale"),
        (first * 4) as u64,
        Some((count * 4) as u64),
    )?;
    let mut out = vec![0u8; count * row_bytes];
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(count);
    if threads <= 1 || count * inp < 65_536 {
        convert(&codes, &scales, &mut out);
    } else {
        let per = count.div_ceil(threads);
        std::thread::scope(|scope| {
            let (mut c_rest, mut s_rest, mut o_rest) =
                (codes.as_slice(), scales.as_slice(), out.as_mut_slice());
            while !s_rest.is_empty() {
                let take = per.min(s_rest.len() / 4);
                let (c_head, c_tail) = c_rest.split_at(take * inp);
                let (s_head, s_tail) = s_rest.split_at(take * 4);
                let (o_head, o_tail) = o_rest.split_at_mut(take * row_bytes);
                (c_rest, s_rest, o_rest) = (c_tail, s_tail, o_tail);
                let conv = &convert;
                scope.spawn(move || conv(c_head, s_head, o_head));
            }
        });
    }
    Ok(out)
}

/// Rows `first..first + count` of an fp8-row matrix, as bf16.
pub(crate) fn fp8_row_bf16(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    rows: (usize, usize),
) -> Result<Vec<u8>, Error> {
    let lut = e4m3_lut();
    fp8_row_map(f, name, out_total, inp, rows, inp * 2, |c, s, dst| {
        let row_iter = c.chunks_exact(inp);
        let scs = s.as_chunks::<4>().0;
        for ((row, sc), dst_row) in row_iter.zip(scs).zip(dst.chunks_exact_mut(inp * 2)) {
            let scale = f32::from_le_bytes(*sc);
            for (&b, slot) in row.iter().zip(dst_row.as_chunks_mut::<2>().0) {
                *slot = narrow(&(lut[b as usize] * scale));
            }
        }
    })
}

/// Rows `first..first + count` of an fp8-row matrix, as fp8_g128.
pub(crate) fn fp8_row_g128(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    rows: (usize, usize),
) -> Result<Vec<u8>, Error> {
    let row_bytes = (inp / 128) * 132;
    fp8_row_map(f, name, out_total, inp, rows, row_bytes, |c, s, dst| {
        let row_iter = c.chunks_exact(inp);
        let scs = s.as_chunks::<4>().0;
        for ((row, sc), dst_row) in row_iter.zip(scs).zip(dst.chunks_exact_mut(row_bytes)) {
            for (src_blk, dst_blk) in row
                .as_chunks::<128>()
                .0
                .iter()
                .zip(dst_row.as_chunks_mut::<132>().0)
            {
                dst_blk[..4].copy_from_slice(sc);
                dst_blk[4..].copy_from_slice(src_blk);
            }
        }
    })
}

/// Packs a rotated trellis matrix in one allocation.
pub(crate) fn pack_turned(
    f: View<'_>,
    name: &str,
    out_total: usize,
    inp: usize,
    k: u32,
    side: i64,
    rows: Option<(usize, usize)>,
) -> Result<Vec<u8>, Error> {
    let tensor = coded(f, &format!("{name}.trellis"))?.0;
    let suh_name = format!("{name}.suh");
    let svh_name = format!("{name}.svh");
    let suh_len = f.byte_len(&suh_name)? as usize;
    let (at, take, out_rows, svh_at, svh_len) = match rows {
        None => (
            0u64,
            f.byte_len(&tensor)? as usize,
            out_total,
            0u64,
            f.byte_len(&svh_name)? as usize,
        ),
        Some((first, count)) => {
            let entry = inp * 128 * k as usize / 8;
            if side == trellis::INPUT_SIDE as i64 || first % 128 != 0 || count % 128 != 0 {
                return Err(Error::DType(format!(
                    "{name}: rows {first}.. are not whole entries"
                )));
            }
            (
                (first / 128 * entry) as u64,
                count / 128 * entry,
                count,
                (2 * first) as u64,
                2 * count,
            )
        }
    };
    let mut out = trellis::alloc_packed(inp, out_rows, side as u32, take + suh_len + svh_len);
    let codes_end = trellis::HEAD + take;
    let suh_end = codes_end + suh_len;
    f.read_into(&tensor, at, &mut out[trellis::HEAD..codes_end])?;
    f.read_into(&suh_name, 0, &mut out[codes_end..suh_end])?;
    f.read_into(&svh_name, svh_at, &mut out[suh_end..])?;
    Ok(out)
}

/// Verifies base expert checksums with bounded batched reads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_experts_batched(
    codes: &File,
    tensor: &str,
    data_range: (u64, u64),
    (layer, p, wtag, idx_k): (usize, &str, &str, &str),
    (n_projs, p_idx, units, unit_bytes, inter, blocks): (usize, usize, usize, usize, usize, usize),
    active: &[usize],
    index: &[i64],
    want: &[u64],
    chan: &[u8],
    block: &[u8],
    cids: Option<&[u8]>,
) -> Result<(), Error> {
    if active.is_empty() || units == 0 {
        return Ok(());
    }
    let (data_a, data_b) = data_range;
    let max_run = (VERIFY_CHUNK_BYTES / unit_bytes.max(1)).max(1);
    let mut buf = Vec::new();
    for &j in active {
        let blk = &block[j * blocks * 2..(j + 1) * blocks * 2];
        let base_slot = (j * n_projs + p_idx) * units;
        let mut u = 0;
        while u < units {
            let slot0 = base_slot + u;
            let off0 = u64::try_from(index[slot0 * 2])
                .map_err(|_| Error::Format(format!("{idx_k}: negative offset")))?;
            let len0 = u64::try_from(index[slot0 * 2 + 1])
                .map_err(|_| Error::Format(format!("{idx_k}: negative length")))?;
            if len0 != unit_bytes as u64
                || off0 < data_a
                || off0.checked_add(len0).is_none_or(|end| end > data_b)
            {
                return Err(Error::Format(format!(
                    "layer {layer} expert {j} {p} unit {u} {wtag}: lies outside {tensor}"
                )));
            }
            let limit = (units - u).min(max_run);
            let mut run = 1;
            while run < limit {
                let slot = base_slot + u + run;
                let off = u64::try_from(index[slot * 2]).ok();
                let len = u64::try_from(index[slot * 2 + 1]).ok();
                let want_off = off0.checked_add((run * unit_bytes) as u64);
                let ok = len == Some(unit_bytes as u64)
                    && off == want_off
                    && off.is_some_and(|o| {
                        o >= data_a
                            && o.checked_add(unit_bytes as u64)
                                .is_some_and(|e| e <= data_b)
                    });
                if !ok {
                    break;
                }
                run += 1;
            }
            let total = run * unit_bytes;
            if buf.len() < total {
                buf.resize(total, 0);
            }
            codes.read_into_one(tensor, off0 - data_a, &mut buf[..total])?;
            for k in 0..run {
                let cur_u = u + k;
                let slot = base_slot + cur_u;
                let c0 = (j * inter + 128 * cur_u) * 2;
                let mut h = Xxh64::new();
                h.update(&buf[k * unit_bytes..(k + 1) * unit_bytes]);
                h.update(&chan[c0..c0 + 256]);
                h.update(blk);
                if let Some(ids) = cids {
                    h.update(&[ids[j]]);
                }
                let got = h.finish();
                if got != want[slot] {
                    return Err(Error::Format(format!(
                        "layer {layer} expert {j} {p} unit {cur_u} {wtag}: base checksum {got:#x} != {:#x}",
                        want[slot]
                    )));
                }
            }
            u += run;
        }
    }
    Ok(())
}

/// Opens local safetensors shards with bounded worker threads.
pub(crate) fn open_local(
    dir: &Path,
    missing: &[&str],
    reads: Reads,
) -> (Vec<(String, Arc<File>)>, bool) {
    if missing.is_empty() {
        return (Vec::new(), true);
    }
    let workers = crate::disk::dir_max_readers(dir).min(missing.len());
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(missing.len()));
    let run_worker = || {
        let mut local = Vec::new();
        loop {
            let idx = next.fetch_add(1, Ordering::Relaxed);
            let Some(&file) = missing.get(idx) else {
                break;
            };
            let path = dir.join(format!("{file}.safetensors"));
            if let Ok(f) = File::open_with(&path, reads) {
                local.push((file.into(), Arc::new(f)));
            }
        }
        if !local.is_empty() {
            out.lock().expect("open_local").extend(local);
        }
    };
    if workers <= 1 {
        run_worker();
    } else {
        std::thread::scope(|scope| {
            for _ in 1..workers {
                let _ = std::thread::Builder::new().spawn_scoped(scope, run_worker);
            }
            run_worker();
        });
    }
    let opened = out.into_inner().expect("open_local");
    let all_ok = opened.len() == missing.len();
    (opened, all_ok)
}

fn projs_of(idx: &File) -> &'static [Proj] {
    match experts::has_gate(idx) {
        true => &Proj::ALL,
        false => &Proj::NO_GATE,
    }
}

/// Trellis forms for one routed layer's projections.
pub(crate) fn layer_forms(
    layer: usize,
    idx: &File,
    widths: &Widths,
    fb: u32,
    codebook_of: &dyn Fn(&str, bool, Proj) -> Result<Codebook, String>,
) -> Result<Forms, String> {
    let projs = projs_of(idx);
    let want_shared = widths.check_layer(layer, projs)? || experts::has_shared(idx);
    let (mut routed, mut shared) = ([None; 3], [None; 3]);
    for &p in projs {
        let kr = widths.get(layer, false, p, fb);
        let ks = widths.get(layer, true, p, fb);
        let book = |k2: u32, is_shared: bool| -> Result<Codebook, String> {
            let file = experts::codes_file(layer, k2);
            let cb = codebook_of(&file, is_shared, p)?;
            let ok = match is_shared {
                true => trellis::turned_for_half(k2, cb).is_some(),
                false => trellis::form_for_half(k2, cb).is_some(),
            };
            let tag = experts::width_tag(k2);
            ok.then_some(cb)
                .ok_or_else(|| format!("layer {layer}: {file}.safetensors lacks {tag} {cb:?}"))
        };
        let rbook = book(kr, false)?;
        routed[p as usize] = Some(match widths.mixed(layer, p) {
            Some(each) => {
                for k2 in experts::distinct(each) {
                    if !k2.is_multiple_of(2) {
                        let tag = experts::width_tag(k2);
                        return Err(format!(
                            "layer {layer}: mixed {} {tag} unsupported",
                            p.name()
                        ));
                    }
                    if book(k2, false)? != rbook {
                        return Err(format!("layer {layer}: mixed {} codebooks", p.name()));
                    }
                }
                trellis::mixed_for(rbook)
                    .ok_or_else(|| format!("layer {layer}: mixed {rbook:?} unsupported"))?
            }
            None => trellis::form_for_half(kr, rbook).ok_or_else(|| {
                let tag = experts::width_tag(kr);
                format!("layer {layer}: {tag} {rbook:?} unsupported")
            })?,
        });
        if want_shared {
            shared[p as usize] = trellis::turned_for_half(ks, book(ks, true)?);
            experts::check_shared_side(idx, layer, ks, p)?;
        }
    }
    Ok(Forms {
        routed,
        shared: want_shared.then_some(shared),
    })
}

/// Opens one bounded chunk of expert index and code shards.
pub(crate) fn open_expert_chunk(
    dir: &Path,
    reads: Reads,
    files_lock: &Mutex<HashMap<String, Arc<File>>>,
    idx_names: &[(usize, String)],
    widths: &Widths,
    fb: u32,
    exists: impl Fn(&str) -> bool,
) -> bool {
    let mut idx_map = HashMap::new();
    let missing_idx: Vec<&str> = {
        let files = files_lock.lock().expect("exlr8 files");
        idx_names
            .iter()
            .filter_map(|(_, f)| match files.get(f) {
                Some(h) => {
                    idx_map.insert(f.clone(), h.clone());
                    None
                }
                None => Some(f.as_str()),
            })
            .collect()
    };
    let (opened_idx, idx_ok) = open_local(dir, &missing_idx, reads);
    if !idx_ok {
        return false;
    }
    idx_map.extend(opened_idx);
    let mut layer_codes = Vec::new();
    let mut all_codes = Vec::new();
    for &(l, ref index) in idx_names {
        let Some(f) = idx_map.get(index) else {
            continue;
        };
        let projs = projs_of(f);
        let Ok(in_manifest) = widths.check_layer(l, projs) else {
            continue;
        };
        let shared = in_manifest || experts::has_shared(f);
        let mut codes = Vec::new();
        experts::layer_code_files(l, widths, fb, projs, shared, &mut codes);
        codes.sort_unstable();
        codes.dedup();
        if codes.is_empty() || !codes.iter().all(|c| exists(c)) {
            continue;
        }
        all_codes.extend(codes.iter().cloned());
        layer_codes.push((l, index.clone(), projs[0], codes));
    }
    all_codes.sort_unstable();
    all_codes.dedup();
    let mut code_map: HashMap<String, Arc<File>> = HashMap::new();
    let missing_codes: Vec<&str> = {
        let files = files_lock.lock().expect("exlr8 files");
        all_codes
            .iter()
            .filter_map(|f| match files.get(f) {
                Some(h) => {
                    code_map.insert(f.clone(), h.clone());
                    None
                }
                None => Some(f.as_str()),
            })
            .collect()
    };
    let (opened_codes, codes_ok) = open_local(dir, &missing_codes, reads);
    if !codes_ok {
        return false;
    }
    code_map.extend(opened_codes);
    let mut ready = Vec::new();
    for (l, index, probe, codes) in layer_codes {
        let Some(idx_f) = idx_map.get(&index) else {
            continue;
        };
        if !codes.iter().all(|c| code_map.contains_key(c)) {
            continue;
        }
        let valid = layer_forms(l, idx_f, widths, fb, &|file, is_shared, p| {
            let cf = code_map.get(file).ok_or_else(String::new)?;
            experts::codebook(cf, is_shared, p).map_err(|e| e.to_string())
        })
        .is_ok();
        let (pk, sk) = (
            widths.get(l, false, probe, fb),
            widths.get(l, true, probe, fb),
        );
        if valid && experts::sizes(idx_f, pk, sk).is_some() {
            ready.push((index, idx_f.clone(), codes));
        }
    }
    if !ready.is_empty() {
        let mut files = files_lock.lock().expect("exlr8 files");
        for (index, idx_f, codes) in ready {
            files.entry(index).or_insert(idx_f);
            for c in codes {
                if let Some(f) = code_map.get(&c) {
                    files.entry(c).or_insert_with(|| f.clone());
                }
            }
        }
    }
    true
}

/// Wraps standalone `exlr8-mtp.safetensors` through `Quant` for fused 3D experts.
fn wrap_exlr8_mtp(dir: &Path, base: Box<dyn Offer>, reads: Reads) -> Result<Box<dyn Offer>, Error> {
    let needs_quant_split = base.slices().iter().any(|s| {
        s.name.starts_with("mtp.")
            && (s.name.ends_with(".gate_up_proj")
                || s.name.ends_with(".gate_up_proj.weight")
                || (s.shape.len() == 3
                    && !s.name.ends_with(".weight")
                    && s.name.ends_with("_proj")))
    });
    if !needs_quant_split {
        return Ok(base);
    }
    let mtp_path = ["dense/exlr8-mtp.safetensors", "exlr8-mtp.safetensors"]
        .into_iter()
        .map(|rel| dir.join(rel))
        .find(|p| p.is_file());
    let Some(mtp_path) = mtp_path else {
        return Ok(base);
    };
    let file = File::open_with(&mtp_path, reads)?;
    let mtp = crate::quant::wrap(dir, Shards::from_files(vec![file]))?;
    Ok(Box::new(crate::OfferOverlay::with_filter(
        mtp,
        base,
        |name, mtp_names| {
            name.starts_with("mtp.")
                && (name.ends_with(".gate_up_proj")
                    || name.ends_with(".gate_up_proj.weight")
                    || mtp_names.contains(&format!("{name}.weight")))
        },
    )))
}

fn open_exlr8(
    path: &std::path::Path,
    manifest: Option<&str>,
    reads: tessera_engine::Reads,
) -> crate::Opened {
    (!path.is_file() && super::is_release(path)).then(|| {
        let base: Box<dyn Offer> = Box::new(super::open_with(path, manifest, reads)?);
        wrap_exlr8_mtp(path, base, reads)
    })
}

crate::loader!(crate::SPECIFIC, open_exlr8);
