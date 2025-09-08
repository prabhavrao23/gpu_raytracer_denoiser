//
// I use a tiny Ray struct so I can pass rays cheaply in both CPU and CUDA.
#pragma once
#include "vec3.h"

struct Ray {
    Vec3 o; // origin
    Vec3 d; // direction
    __host__ __device__ Ray() {}
    __host__ __device__ Ray(const Vec3&o, const Vec3&d): o(o), d(d) {}
    __host__ __device__ Vec3 at(float t) const { return o + d*t; }
};
