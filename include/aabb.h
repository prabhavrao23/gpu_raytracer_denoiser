//
// Minimal AABB for an optional BVH. I include this to demonstrate awareness of acceleration structures.
#pragma once
#include "vec3.h"
#include <algorithm>

struct AABB {
    Vec3 mn, mx;
    AABB(): mn(), mx() {}
    AABB(const Vec3& a, const Vec3& b): mn(a), mx(b) {}
};

inline bool aabb_hit(const AABB& box, const Vec3& ro, const Vec3& rd, float tmin, float tmax){
    for(int i=0;i<3;++i){
        float ro_i = i==0?ro.x:(i==1?ro.y:ro.z);
        float rd_i = i==0?rd.x:(i==1?rd.y:rd.z);
        float inv = 1.0f / (fabsf(rd_i)<1e-8f ? (rd_i>0?1e-8f:-1e-8f) : rd_i);
        float t0 = ((i==0?box.mn.x:(i==1?box.mn.y:box.mn.z)) - ro_i) * inv;
        float t1 = ((i==0?box.mx.x:(i==1?box.mx.y:box.mx.z)) - ro_i) * inv;
        if (t0>t1) std::swap(t0,t1);
        tmin = t0>tmin?t0:tmin;
        tmax = t1<tmax?t1:tmax;
        if (tmax<=tmin) return false;
    }
    return true;
}
