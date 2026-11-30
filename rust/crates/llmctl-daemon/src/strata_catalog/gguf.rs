//! Read model identity from GGUF metadata without mapping tensor data.
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

fn number<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    r.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn count(r: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(number(r)?))
}
fn kind(r: &mut impl Read) -> io::Result<u32> {
    Ok(u32::from_le_bytes(number(r)?))
}
fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid GGUF metadata")
}

fn string(r: &mut impl Read) -> io::Result<String> {
    let len = count(r)?;
    if len > 4096 {
        return Err(invalid());
    }
    let mut bytes = vec![0; len as usize];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|_| invalid())
}

fn skip(r: &mut BufReader<File>, ty: u32, n: u64) -> io::Result<()> {
    if ty == 8 {
        if n > 1_000_000 {
            return Err(invalid());
        }
        for _ in 0..n {
            let len = i64::try_from(count(r)?).map_err(|_| invalid())?;
            r.seek(SeekFrom::Current(len))?;
        }
        return Ok(());
    }
    let size = match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return Err(invalid()),
    };
    let bytes = n
        .checked_mul(size)
        .and_then(|v| i64::try_from(v).ok())
        .ok_or_else(invalid)?;
    r.seek(SeekFrom::Current(bytes))?;
    Ok(())
}

fn architecture(path: &Path) -> io::Result<String> {
    let mut r = BufReader::new(File::open(path)?);
    if number::<4>(&mut r)? != *b"GGUF" || kind(&mut r)? != 3 {
        return Err(invalid());
    }
    let tensors = count(&mut r)?;
    // Some split exports keep only metadata in shard one.
    if tensors == 0
        && !path
            .file_stem()
            .is_some_and(|s| s.to_string_lossy().contains("-00001-of-"))
    {
        return Err(invalid());
    }
    for _ in 0..count(&mut r)?.min(4096) {
        let key = string(&mut r)?;
        let ty = kind(&mut r)?;
        if ty == 8 && key == "general.architecture" {
            return string(&mut r);
        }
        let (ty, n) = if ty == 9 {
            (kind(&mut r)?, count(&mut r)?)
        } else {
            (ty, 1)
        };
        skip(&mut r, ty, n)?;
    }
    Err(invalid())
}

fn has_header(path: &Path) -> bool {
    path.is_file()
        && File::open(path)
            .and_then(|mut r| number::<8>(&mut r))
            .is_ok_and(|b| b == *b"GGUF\x03\0\0\0")
}

/// A first shard or a single-file model. Check that each named shard is present.
pub(super) fn complete(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    if let Some((left, total)) = stem.rsplit_once("-of-") {
        if let Some((base, first)) = left.rsplit_once('-') {
            if first.len() == 5 && total.len() == 5 && total.bytes().all(|c| c.is_ascii_digit()) {
                let n = total.parse::<u32>().unwrap_or(0);
                return first == "00001"
                    && n > 0
                    && (1..=n).all(|i| {
                        has_header(&path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf")))
                    });
            }
        }
    }
    has_header(path)
}

pub(super) fn compatible(path: &Path) -> bool {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    if [
        "mmproj",
        "vocab",
        "draft",
        "dspark",
        "engram",
        "embedding",
        "mtp-",
        "-mtp.gguf",
        "-ple.",
        "-dense.gguf",
    ]
    .iter()
    .any(|word| name.contains(word))
        || !complete(path)
    {
        return false;
    }
    match architecture(path).as_deref() {
        Ok("qwen4exp" | "deepseek41" | "glm5-next") => true,
        Ok("qwen35moe") => name.contains("35b-a3b") && name.contains("3.6"),
        _ => false,
    }
}
