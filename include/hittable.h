//
// I define a simple interface for objects I can ray-intersect.
// For brevity I only implement spheres and a ground plane.
#pragma once
#include "vec3.h"
#include "ray.h"

struct Hit {
    float t;
    Vec3 p;
    Vec3 n;
    int  mat; // material id
    __host__ __device__ Hit(): t(-1), p(), n(), mat(0) {}
};

struct Hittable {
    virtual ~Hittable() {}
    virtual bool hit(const Ray& r, float tmin, float tmax, Hit& out) const = 0;
};
