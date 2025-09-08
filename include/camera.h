//
// I keep a pinhole camera with simple FOV and aspect ratio. Good enough for demos.
#pragma once
#include "vec3.h"
#include <cmath>

struct Camera {
    Vec3 origin, llc, horiz, vert;
    Camera(Vec3 lookfrom, Vec3 lookat, Vec3 vup, float vfov_deg, float aspect){
        float vfov = vfov_deg * 3.14159265f / 180.f;
        float h = tanf(vfov/2.f);
        float viewport_height = 2.f * h;
        float viewport_width = aspect * viewport_height;
        Vec3 w = (lookfrom - lookat).norm();
        Vec3 u = vup.cross(w).norm();
        Vec3 v = w.cross(u);
        origin = lookfrom;
        horiz = u * viewport_width;
        vert  = v * viewport_height;
        llc   = origin - horiz/2.f - vert/2.f - w;
    }
    __host__ __device__ Ray get_ray(float s, float t) const {
        return Ray(origin, (llc + horiz*s + vert*t - origin).norm());
    }
};
