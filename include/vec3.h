//
// I wrote this Vec3 to keep math self-contained and easy to audit.
// It is minimal but covers operations I need for ray tracing.
#pragma once
#include <cmath>
#include <algorithm>
#include <random>

struct Vec3 {
    float x, y, z;
    __host__ __device__ Vec3(): x(0), y(0), z(0) {}
    __host__ __device__ Vec3(float x, float y, float z): x(x), y(y), z(z) {}

    __host__ __device__ Vec3 operator+(const Vec3& o) const { return Vec3(x+o.x, y+o.y, z+o.z); }
    __host__ __device__ Vec3 operator-(const Vec3& o) const { return Vec3(x-o.x, y-o.y, z-o.z); }
    __host__ __device__ Vec3 operator*(float s) const { return Vec3(x*s, y*s, z*s); }
    __host__ __device__ Vec3 operator/(float s) const { return Vec3(x/s, y/s, z/s); }
    __host__ __device__ Vec3& operator+=(const Vec3& o){ x+=o.x; y+=o.y; z+=o.z; return *this; }
    __host__ __device__ Vec3& operator*=(float s){ x*=s; y*=s; z*=s; return *this; }

    __host__ __device__ float dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    __host__ __device__ Vec3 cross(const Vec3& o) const {
        return Vec3(y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x);
    }
    __host__ __device__ float length() const { return std::sqrtf(x*x+y*y+z*z); }
    __host__ __device__ Vec3 norm() const { float L = length(); return L>0? (*this)/L : *this; }
};

__host__ __device__ inline Vec3 hadamard(const Vec3&a, const Vec3&b){ return Vec3(a.x*b.x, a.y*b.y, a.z*b.z); }
__host__ __device__ inline Vec3 reflect(const Vec3&v, const Vec3&n){ return v - n*(2.f*v.dot(n)); }
