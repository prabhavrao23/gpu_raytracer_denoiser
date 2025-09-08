//
// I wrote the CPU path tracer first to validate correctness, then ported to CUDA.
// I keep the integrator simple: up to 'max_depth' bounces with lambert/metal materials.
#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <chrono>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "vec3.h"
#include "ray.h"
#include "hittable.h"
#include "sphere.h"
#include "plane.h"
#include "camera.h"
#include "materials.h"
#include "bvh.h"

struct Scene {
    std::vector<Sphere> spheres;
    Plane ground = Plane(-1000.f, 0);
    bool use_bvh = true;
    BVH bvh;
};

// I store a tiny scene in JSON-like input to keep it simple (parsed manually in real code you'd use a library).
Scene default_scene(){
    Scene s;
    s.spheres.emplace_back(Vec3(0,0,-1.5), 0.5f, 0);   // lambert
    s.spheres.emplace_back(Vec3(1,0,-2.5), 0.5f, 1);   // metal
    s.spheres.emplace_back(Vec3(-1,0,-2.0), 0.5f, 0);  // lambert
    if (s.use_bvh) s.bvh.build(s.spheres);
    return s;
}

bool scene_hit(const Scene& s, const Ray& r, float tmin, float tmax, Hit& out){
    bool hit_any = false;
    Hit temp;
    float closest = tmax;
    if(s.use_bvh){
        if(s.bvh.hit(r,tmin,tmax,temp)){ hit_any=true; closest=temp.t; out=temp; }
    } else {
        for (const auto& sp : s.spheres){
            if (sp.hit(r, tmin, closest, temp)){
                hit_any = true;
                closest = temp.t;
                out = temp;
            }
        }
    }
    // I also check ground plane
    Hit g;
    if (s.ground.hit(r, tmin, closest, g)){
        hit_any = true;
        closest = g.t;
        out = g;
    }
    return hit_any;
}

Vec3 ray_color(const Scene& scene, const Ray& r, RNG& rng, int depth){
    if(depth<=0) return Vec3(0,0,0);
    Hit h;
    if(scene_hit(scene, r, 0.001f, 1e9, h)){
        Vec3 atten, outdir;
        if(scatter(h.mat, r.d, h.n, rng, atten, outdir)){
            return hadamard(atten, ray_color(scene, Ray(h.p + h.n*0.001f, outdir), rng, depth-1));
        }
        return Vec3(0,0,0);
    }
    // sky gradient
    float t = 0.5f*(r.d.y+1.f);
    return Vec3(1,1,1)*(1.f-t) + Vec3(0.5f,0.7f,1.f)*t;
}

int main(int argc, char** argv){
    // I accept a scene file path and an output ppm path, but load a default scene for simplicity.
    if (argc < 3){
        std::cerr << "Usage: " << argv[0] << " scene.json output.ppm\n";
        return 1;
    }

    int W=640, H=360;
    int spp = 32; // samples per pixel
    int max_depth = 4;

    Camera cam(Vec3(0,1,1.5), Vec3(0,0,-2), Vec3(0,1,0), 45.f, float(W)/H);
    Scene scene = default_scene();

    std::vector<Vec3> fb(W*H);

    auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel
    {
        RNG rng(1337u + (
        #ifdef _OPENMP
            omp_get_thread_num()
        #else
            0
        #endif
        ));
        #pragma omp for schedule(dynamic, 1)
        for(int y=0;y<H;++y){
            for(int x=0;x<W;++x){
                Vec3 col(0,0,0);
                for(int s=0;s<spp;++s){
                    float u = (x + rng.rnd()) / float(W);
                    float v = (y + rng.rnd()) / float(H);
                    Ray r = cam.get_ray(u,v);
                    col += ray_color(scene, r, rng, max_depth);
                }
                col *= (1.f/float(spp));
                // gamma correction
                col = Vec3(std::sqrtf(col.x), std::sqrtf(col.y), std::sqrtf(col.z));
                fb[(H-1-y)*W + x] = col;
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dt = t1 - t0;
    std::cerr << "CPU render time: " << dt.count() << "s\n";

    std::ofstream out(argv[2], std::ios::binary);
    out << "P6\n" << W << " " << H << "\n255\n";
    for(auto& c: fb){
        unsigned char r = (unsigned char)std::clamp(c.x*255.f, 0.f, 255.f);
        unsigned char g = (unsigned char)std::clamp(c.y*255.f, 0.f, 255.f);
        unsigned char b = (unsigned char)std::clamp(c.z*255.f, 0.f, 255.f);
        out.write((char*)&r,1); out.write((char*)&g,1); out.write((char*)&b,1);
    }
    return 0;
}
