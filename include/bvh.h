//
// This is a very small BVH just to show I can implement one.
// For simplicity, I store only spheres in the BVH in this demo.
#pragma once
#include <vector>
#include <memory>
#include <algorithm>
#include "vec3.h"
#include "ray.h"
#include "hittable.h"
#include "sphere.h"
#include "aabb.h"

struct BVHNode {
    AABB box;
    int left = -1, right = -1;
    int start = 0, count = 0; // leaf range into indices
};

struct BVH {
    std::vector<Sphere> spheres;
    std::vector<int>    indices;
    std::vector<BVHNode> nodes;

    // I build a median-split BVH for spheres by x centroid.
    void build(const std::vector<Sphere>& objs){
        spheres = objs;
        indices.resize(spheres.size());
        for (int i=0;i<(int)indices.size();++i) indices[i]=i;
        nodes.clear();
        nodes.reserve(indices.size()*2);
        build_node(0, indices.size());
    }

    int build_node(int begin, int end){
        int id = nodes.size();
        nodes.push_back({});
        BVHNode& n = nodes.back();

        // compute bounds
        Vec3 mn( 1e9, 1e9, 1e9), mx(-1e9,-1e9,-1e9);
        for(int i=begin;i<end;++i){
            const auto& s = spheres[indices[i]];
            Vec3 a = s.c - Vec3(s.r,s.r,s.r);
            Vec3 b = s.c + Vec3(s.r,s.r,s.r);
            mn.x = std::min(mn.x, a.x); mn.y = std::min(mn.y, a.y); mn.z = std::min(mn.z, a.z);
            mx.x = std::max(mx.x, b.x); mx.y = std::max(mx.y, b.y); mx.z = std::max(mx.z, b.z);
        }
        n.box = AABB(mn,mx);

        int count = end-begin;
        if (count <= 2){
            n.start = begin; n.count = count;
            return id;
        }
        int mid = (begin+end)/2;
        std::nth_element(indices.begin()+begin, indices.begin()+mid, indices.begin()+end, [&](int a, int b){
            return spheres[a].c.x < spheres[b].c.x;
        });
        n.left  = build_node(begin, mid);
        n.right = build_node(mid, end);
        return id;
    }

    bool hit_node(int id, const Ray& r, float tmin, float tmax, Hit& out, float& closest) const {
        const BVHNode& n = nodes[id];
        if(!aabb_hit(n.box, r.o, r.d, tmin, tmax)) return false;
        bool hit_any = false;
        if(n.count>0){
            for(int i=0;i<n.count;++i){
                const Sphere& s = spheres[indices[n.start+i]];
                Hit h;
                if(s.hit(r, tmin, closest, h)){ hit_any=true; closest=h.t; out=h; }
            }
        } else {
            if(n.left!=-1)  hit_any |= hit_node(n.left, r, tmin, closest, out, closest);
            if(n.right!=-1) hit_any |= hit_node(n.right, r, tmin, closest, out, closest);
        }
        return hit_any;
    }

    bool hit(const Ray& r, float tmin, float tmax, Hit& out) const {
        float closest = tmax;
        return hit_node(0, r, tmin, tmax, out, closest);
    }
};
