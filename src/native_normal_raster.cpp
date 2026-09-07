// CPU orthographic triangle rasterizer; preserves original faces and winding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int raster_normals(
    const double* view, const int64_t* faces, const double* face_normals,
    const double* vertex_normals, int64_t n_faces, int size,
    float* flat, float* smooth, uint8_t* mask) {
  try {
    std::vector<double> depth(size_t(size) * size,
                              -std::numeric_limits<double>::infinity());
    for (int64_t f = 0; f < n_faces; ++f) {
      double x[3], y[3], z[3];
      int64_t indices[3];
      for (int k = 0; k < 3; ++k) {
        indices[k] = faces[3 * f + k];
        const double* v = view + 3 * indices[k];
        x[k] = (v[0] + 1.) * size / 2.;
        y[k] = (1. - v[1]) * size / 2.;
        z[k] = v[2];
      }
      const double denom = (y[1] - y[2]) * (x[0] - x[2]) +
                           (x[2] - x[1]) * (y[0] - y[2]);
      if (std::abs(denom) < 1e-12) continue;
      int lo_x = std::max(0, int(std::floor(std::min({x[0], x[1], x[2]}))));
      int hi_x = std::min(size - 1, int(std::ceil(std::max({x[0], x[1], x[2]}))));
      int lo_y = std::max(0, int(std::floor(std::min({y[0], y[1], y[2]}))));
      int hi_y = std::min(size - 1, int(std::ceil(std::max({y[0], y[1], y[2]}))));
      const double* fn = face_normals + 3 * f;
      double fnorm = std::sqrt(fn[0]*fn[0]+fn[1]*fn[1]+fn[2]*fn[2]);
      if (fnorm < 1e-12) continue;
      const double face_sign = fn[2] < 0 ? -1. : 1.;
      for (int yy = lo_y; yy <= hi_y; ++yy) {
        for (int xx = lo_x; xx <= hi_x; ++xx) {
          double px = xx + .5, py = yy + .5;
          double a = ((y[1]-y[2])*(px-x[2])+(x[2]-x[1])*(py-y[2])) / denom;
          double b = ((y[2]-y[0])*(px-x[2])+(x[0]-x[2])*(py-y[2])) / denom;
          double c = 1. - a - b;
          if (a < -1e-9 || b < -1e-9 || c < -1e-9) continue;
          double zz = a*z[0]+b*z[1]+c*z[2];
          size_t pixel = size_t(yy)*size+xx;
          if (zz <= depth[pixel]) continue;
          double n[3];
          for (int k = 0; k < 3; ++k)
            n[k] = a*vertex_normals[3*indices[0]+k]+
                   b*vertex_normals[3*indices[1]+k]+
                   c*vertex_normals[3*indices[2]+k];
          double norm = std::max(std::sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]), 1e-12);
          double sign = n[2] < 0 ? -1. : 1.;
          depth[pixel] = zz;
          mask[pixel] = 1;
          for (int k = 0; k < 3; ++k) {
            flat[3*pixel+k] = float(face_sign*fn[k]/fnorm);
            smooth[3*pixel+k] = float(sign*n[k]/norm);
          }
        }
      }
    }
    return 0;
  } catch (...) { return 1; }
}
