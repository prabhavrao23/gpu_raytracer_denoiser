//
// A simple horizontal plane as ground. Normal points up (0,1,0).
#pragma once
#include "hittable.h"

struct Plane: public Hittable {
    float y; int mat;
    Plane(float y, int mat): y(y), mat(mat) {}
    bool hit(const Ray& ray, float tmin, float tmax, Hit& out) const override {
        // plane y = const; solve o.y + t*d.y = y
        float denom = ray.d.y;
        if (fabsf(denom) < 1e-6f) return false;
        float t = (y - ray.o.y) / denom;
        if (t < tmin || t > tmax) return false;
        out.t = t;
        out.p = ray.at(t);
        out.n = Vec3(0,1,0);
        out.mat = mat;
        return true;
    }
};
