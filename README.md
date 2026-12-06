# raytracing-rust

Ray tracing in a weekend in Rust, ported from
[raytracing-c](https://github.com/aguspiza/raytracing-c). It writes the same
`ray.tga`, byte for byte, as the C, Nim (branch `optimized`), Goose, Bend and
[Valk](https://github.com/aguspiza/raytracing-valk) ports.

Written blind, without building it locally: GitHub Actions builds it, checks
the sha256 of `ray.tga` (`test.sh`) and benchmarks it against C on the same
runner (`bench.sh`). The first push matched both hashes.

```
RUSTFLAGS="-C target-cpu=native" cargo build --release
./target/release/ray [samples] [--threads n]
./test.sh     # ray.tga byte-identical at 1 spp / 1 thread and 4 spp / all threads
./bench.sh    # against ../raytracing-c, on this machine
```

## Same image as C

Everything is `f32`, operation by operation as in `main.c`. Rust never fuses
multiply-adds by itself, so nothing like gcc's `-ffp-contract=off` is needed.
`tanf` and `powf` come from the C library through `extern "C"`, as in C. These
two declarations are the only `unsafe` code. Rust's own `f32::powf` would call
the same libm function, but declaring them makes that explicit.

## Layout

- **Scene**: a struct of `Vec<f32>` (centres, `r * r`, radius) and the
  materials, built once and shared read-only by the threads.
- **Hit test**: the C port's two passes. The first walks zipped slices
  (`iter_mut().zip(...)`), which removes the bounds checks, so LLVM vectorizes
  it as gcc does the C loop. Each thread has its own scratch buffers for it.
- **Threads**: `std::thread::scope` with one worker per CPU, taking rows one at
  a time from an `AtomicUsize`, like OpenMP's `schedule(dynamic, 1)`.

## Timing

GitHub Actions `ubuntu-latest` (AMD EPYC 9V74, 4 threads), rustc 1.100.1,
`-C target-cpu=native`, release profile with fat LTO, one codegen unit and
`panic = "abort"`. C is raytracing-c with gcc `-O3 -march=native -fopenmp`,
built and run on the same runner. Median of 3 runs.

| Run | C | Rust | Rust vs C |
| --- | --- | --- | --- |
| 4 spp, 1 thread | 2.24 s | 1.65 s | 0.74× |
| 4 spp, 4 threads | 0.89 s | 0.69 s | 0.78× |
| 64 spp, 4 threads | 14.20 s | 10.91 s | 0.77× |
| Peak RAM | 6.2-6.6 MB | 6.7-7.1 MB | |
| Binary, stripped | 22 KB | 352 KB | |

Rust is about a quarter faster than C here. It is the same algorithm, so the
gap is in code generation: LLVM against gcc, and LTO over the whole program.
Not investigated further.
