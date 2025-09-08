//
// I keep the sphere math compact; it is a good baseline for performance tests.
#pragma once
#include "hittable.h"

struct Sphere: public Hittable {
    Vec3 c; float r; int mat;
    Sphere(const Vec3& c, float r, int mat): c(c), r(r), mat(mat) {}
    bool hit(const Ray& ray, float tmin, float tmax, Hit& out) const override {
        Vec3 oc = ray.o - c;
        float b = oc.dot(ray.d);
        float c2 = oc.dot(oc) - r*r;
        float disc = b*b - c2;
        if (disc < 0) return false;
        float s = std::sqrtf(disc);
        float t = -b - s;
        if (t < tmin || t > tmax) { t = -b + s; if (t < tmin || t > tmax) return false; }
        out.t = t;
        out.p = ray.at(t);
        out.n = (out.p - c) / r;
        out.mat = mat;
        return true;
    }
};
