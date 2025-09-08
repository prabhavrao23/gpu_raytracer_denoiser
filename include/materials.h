//
// I keep two materials: lambertian (diffuse) and metal (specular).
// I use integer ids to pick behavior to keep data compact.
#pragma once
#include "vec3.h"
#include <random>

struct RNG {
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;
    RNG(unsigned seed=42): gen(seed), dist(0.0f,1.0f) {}
    float rnd(){ return dist(gen); }
};

inline Vec3 random_in_unit_sphere(RNG& rng){
    while(true){
        Vec3 p(rng.rnd()*2.f-1.f, rng.rnd()*2.f-1.f, rng.rnd()*2.f-1.f);
        if (p.dot(p) < 1.f) return p;
    }
}

inline bool scatter(int mat, const Vec3& in_dir, const Vec3& normal, RNG& rng, Vec3& attenuation, Vec3& out_dir){
    if(mat==0){ // lambert
        Vec3 target = normal + random_in_unit_sphere(rng).norm();
        out_dir = target.norm();
        attenuation = Vec3(0.8f, 0.85f, 0.9f);
        return true;
    } else { // metal
        Vec3 refl = reflect(in_dir, normal);
        out_dir = (refl + random_in_unit_sphere(rng)*0.05f).norm();
        attenuation = Vec3(0.9f, 0.9f, 0.9f);
        return (out_dir.dot(normal) > 0);
    }
}
