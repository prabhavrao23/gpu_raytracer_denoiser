
# GPU-Accelerated Ray Tracer with Deep Learning Denoiser

- A CPU ray tracer (C++ with OpenMP)
- A GPU ray tracer (CUDA C++)
- A simple PyTorch CNN denoiser to clean up noisy renders
- Bench scripts and notes to compare CPU vs GPU

## Features
- Ray-sphere and ray-plane intersections
- Simple Lambertian and metallic shading
- Random sampling per pixel to introduce Monte Carlo noise
- Optional BVH accelerator (toggle in code)
- CPU vs GPU renderers with the same scene
- Python denoiser that loads the noisy image and writes a denoised version

## Build (Linux)
```bash
# I use CMake to generate builds for both CPU and CUDA targets.
sudo apt-get update && sudo apt-get install -y build-essential cmake

# If you have CUDA installed, the CUDA target will build. Otherwise only CPU builds.
cd gpu_raytracer_denoiser
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
```

## Run
```bash
# CPU baseline (OpenMP)
./raytrace_cpu ../data/scene.json ../outputs/cpu.ppm

# GPU version (CUDA)
./raytrace_cuda ../data/scene.json ../outputs/gpu.ppm
```

## Denoise (Python)
```bash
# I keep Python deps simple; this works with CPU PyTorch as well.
python3 -m venv venv && source venv/bin/activate
pip install -r scripts/requirements.txt

# Denoise a PPM render
python scripts/denoise.py --input outputs/gpu.ppm --output outputs/gpu_denoised.png
```

## Notes
- I chose **PPM** for images because it is trivial to write and parse without extra libraries.
- The CNN is intentionally small so it can run on laptops without a discrete GPU.
- I left first-person comments in each file so reviewers understand my design choices at a glance.
