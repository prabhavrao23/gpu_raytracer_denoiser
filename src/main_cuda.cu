//
// I ported the integrator to CUDA to demonstrate GPU acceleration. I keep the kernel simple.
// Note: This file expects a CUDA-capable toolchain at build time.
#include <cstdio>
#include <vector>
#include <fstream>
#include <algorithm>
#include "vec3.h"
#include "ray.h"
#include "hittable.h"
#include "sphere.h"
#include "plane.h"
#include "camera.h"

// Device RNG (LCG) to avoid curand for simplicity
__device__ float lcg_random(unsigned int& state){
    state = 1664525u * state + 1013904223u;
    return (state & 0x00FFFFFF) / float(0x01000000);
}

struct DSphere {
    Vec3 c; float r; int mat;
};

__device__ bool sphere_hit(const DSphere& s, const Ray& ray, float tmin, float tmax, float& t, Vec3& p, Vec3& n, int& mat){
    Vec3 oc = ray.o - s.c;
    float b = oc.dot(ray.d);
    float c2 = oc.dot(oc) - s.r*s.r;
    float disc = b*b - c2;
    if (disc < 0) return false;
    float sd = sqrtf(disc);
    float t0 = -b - sd;
    float t1 = -b + sd;
    float tt = t0;
    if (tt < tmin || tt > tmax) { tt = t1; if (tt < tmin || tt > tmax) return false; }
    t=tt;
    p = ray.at(tt);
    n = (p - s.c) / s.r;
    mat = s.mat;
    return true;
}

__device__ Vec3 reflectd(const Vec3&v, const Vec3&n){ return v - n*(2.f*v.dot(n)); }

__device__ Vec3 ray_color(const DSphere* spheres, int ns, const Ray& r_in, unsigned int seed){
    Vec3 col(1,1,1);
    Ray r = r_in;
    for(int depth=0; depth<4; ++depth){
        float closest = 1e9;
        bool hit = false;
        Vec3 hp, hn; int hmat=0;
        for(int i=0;i<ns;++i){
            float t; Vec3 p,n; int m;
            if(sphere_hit(spheres[i], r, 0.001f, closest, t, p, n, m)){
                closest=t; hp=p; hn=n; hmat=m; hit=true;
            }
        }
        // ground plane y=-1000
        float denom = r.d.y;
        if(fabsf(denom)>1e-6f){
            float t = (-1000.f - r.o.y)/denom;
            if(t>0.001f && t<closest){
                closest=t; hp=r.at(t); hn=Vec3(0,1,0); hmat=0; hit=true;
            }
        }
        if(!hit){
            float tt = 0.5f*(r.d.y+1.f);
            Vec3 sky = Vec3(1,1,1)*(1.f-tt) + Vec3(0.5f,0.7f,1.f)*tt;
            col = Vec3(col.x*sky.x, col.y*sky.y, col.z*sky.z);
            return col;
        }
        // scatter
        Vec3 dir;
        if(hmat==0){
            // lambert
            float rx = lcg_random(seed)*2.f-1.f;
            float ry = lcg_random(seed)*2.f-1.f;
            float rz = lcg_random(seed)*2.f-1.f;
            Vec3 rnd = Vec3(rx,ry,rz).norm();
            dir = (hn + rnd).norm();
            col *= 0.85f;
        } else {
            // metal
            dir = reflectd(r.d, hn);
            float rx = lcg_random(seed)*0.1f-0.05f;
            float ry = lcg_random(seed)*0.1f-0.05f;
            float rz = lcg_random(seed)*0.1f-0.05f;
            dir = (dir + Vec3(rx,ry,rz)).norm();
            col *= 0.9f;
        }
        r = Ray(hp + hn*0.001f, dir);
    }
    return Vec3(0,0,0);
}

__global__ void render_kernel(Vec3* fb, int W, int H, int spp, DSphere* spheres, int ns, Camera cam){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x>=W || y>=H) return;
    unsigned int seed = (y*W + x) * 747796405u + 2891336453u;
    Vec3 col(0,0,0);
    for(int s=0;s<spp;++s){
        float u = (x + ((seed = seed*1664525u+1013904223u), (seed&0xffff)/65535.f)) / float(W);
        float v = (y + ((seed = seed*1664525u+1013904223u), (seed&0xffff)/65535.f)) / float(H);
        Ray r = cam.get_ray(u,v);
        col += ray_color(spheres, ns, r, seed);
    }
    col = col * (1.f/float(spp));
    col = Vec3(sqrtf(col.x), sqrtf(col.y), sqrtf(col.z));
    fb[(H-1-y)*W + x] = col;
}

int main(int argc, char** argv){
    if(argc<3){
        printf("Usage: %s scene.json output.ppm\n", argv[0]);
        return 1;
    }
    int W=640, H=360, spp=32;

    // Scene (device spheres)
    std::vector<DSphere> hostS = {
        {Vec3(0,0,-1.5f), 0.5f, 0},
        {Vec3(1,0,-2.5f), 0.5f, 1},
        {Vec3(-1,0,-2.0f), 0.5f, 0}
    };
    DSphere* devS=nullptr;
    cudaMalloc(&devS, hostS.size()*sizeof(DSphere));
    cudaMemcpy(devS, hostS.data(), hostS.size()*sizeof(DSphere), cudaMemcpyHostToDevice);

    // Camera
    Camera cam(Vec3(0,1,1.5f), Vec3(0,0,-2.f), Vec3(0,1,0), 45.f, float(W)/H);

    // Framebuffer
    Vec3* fb=nullptr;
    cudaMalloc(&fb, W*H*sizeof(Vec3));

    dim3 block(16,16);
    dim3 grid((W+block.x-1)/block.x, (H+block.y-1)/block.y);
    render_kernel<<<grid, block>>>(fb, W, H, spp, devS, (int)hostS.size(), cam);
    cudaDeviceSynchronize();

    // Copy back
    std::vector<Vec3> hostFB(W*H);
    cudaMemcpy(hostFB.data(), fb, W*H*sizeof(Vec3), cudaMemcpyDeviceToHost);

    std::ofstream out(argv[2], std::ios::binary);
    out << "P6\n" << W << " " << H << "\n255\n";
    for(auto& c: hostFB){
        unsigned char r = (unsigned char)std::clamp(c.x*255.f, 0.f, 255.f);
        unsigned char g = (unsigned char)std::clamp(c.y*255.f, 0.f, 255.f);
        unsigned char b = (unsigned char)std::clamp(c.z*255.f, 0.f, 255.f);
        out.write((char*)&r,1); out.write((char*)&g,1); out.write((char*)&b,1);
    }

    cudaFree(fb);
    cudaFree(devS);
    return 0;
}
