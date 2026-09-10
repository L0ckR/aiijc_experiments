// CPU orthographic two-pass depth rasterizer. Preserves faces and winding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" int raster_layered_depth(
    const double* view, const int64_t* faces, const double* area_normals,
    int64_t n_faces, int size, double epsilon, double* depth1,
    double* depth2, uint8_t* mask1, uint8_t* mask2) {
  try {
    const size_t pixels = size_t(size) * size;
    std::vector<double> first(pixels, -std::numeric_limits<double>::infinity());

    // The first pass is deliberately independent of face order.
    for (int64_t f = 0; f < n_faces; ++f) {
      double x[3], y[3], z[3];
      for (int k = 0; k < 3; ++k) {
        const double* v = view + 3 * faces[3 * f + k];
        x[k] = (v[0] + 1.) * size / 2.;
        y[k] = (1. - v[1]) * size / 2.;
        z[k] = v[2];
      }
      const double denom = (y[1] - y[2]) * (x[0] - x[2]) +
                           (x[2] - x[1]) * (y[0] - y[2]);
      if (std::abs(denom) < 1e-12) continue;
      const double* normal = area_normals + 3 * f;
      const double normal_length = std::sqrt(
          normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
      if (normal_length < 1e-12) continue;
      const int lo_x = std::max(0, int(std::floor(std::min({x[0], x[1], x[2]}))));
      const int hi_x = std::min(size - 1, int(std::ceil(std::max({x[0], x[1], x[2]}))));
      const int lo_y = std::max(0, int(std::floor(std::min({y[0], y[1], y[2]}))));
      const int hi_y = std::min(size - 1, int(std::ceil(std::max({y[0], y[1], y[2]}))));
      for (int yy = lo_y; yy <= hi_y; ++yy) {
        for (int xx = lo_x; xx <= hi_x; ++xx) {
          const double px = xx + .5, py = yy + .5;
          const double a = ((y[1] - y[2]) * (px - x[2]) +
                            (x[2] - x[1]) * (py - y[2])) / denom;
          const double b = ((y[2] - y[0]) * (px - x[2]) +
                            (x[0] - x[2]) * (py - y[2])) / denom;
          const double c = 1. - a - b;
          if (a < -1e-9 || b < -1e-9 || c < -1e-9) continue;
          const double zz = a * z[0] + b * z[1] + c * z[2];
          const size_t pixel = size_t(yy) * size + xx;
          if (zz > first[pixel]) first[pixel] = zz;
        }
      }
    }

    for (size_t pixel = 0; pixel < pixels; ++pixel) {
      if (std::isfinite(first[pixel])) {
        depth1[pixel] = first[pixel];
        mask1[pixel] = 1;
      }
    }

    std::vector<double> second(pixels, -std::numeric_limits<double>::infinity());
    // This pass always compares to the completed first pass, never to an
    // incremental candidate. Thus epsilon clusters remain face-order invariant.
    for (int64_t f = 0; f < n_faces; ++f) {
      double x[3], y[3], z[3];
      for (int k = 0; k < 3; ++k) {
        const double* v = view + 3 * faces[3 * f + k];
        x[k] = (v[0] + 1.) * size / 2.;
        y[k] = (1. - v[1]) * size / 2.;
        z[k] = v[2];
      }
      const double denom = (y[1] - y[2]) * (x[0] - x[2]) +
                           (x[2] - x[1]) * (y[0] - y[2]);
      if (std::abs(denom) < 1e-12) continue;
      const double* normal = area_normals + 3 * f;
      const double normal_length = std::sqrt(
          normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
      if (normal_length < 1e-12) continue;
      const int lo_x = std::max(0, int(std::floor(std::min({x[0], x[1], x[2]}))));
      const int hi_x = std::min(size - 1, int(std::ceil(std::max({x[0], x[1], x[2]}))));
      const int lo_y = std::max(0, int(std::floor(std::min({y[0], y[1], y[2]}))));
      const int hi_y = std::min(size - 1, int(std::ceil(std::max({y[0], y[1], y[2]}))));
      for (int yy = lo_y; yy <= hi_y; ++yy) {
        for (int xx = lo_x; xx <= hi_x; ++xx) {
          const double px = xx + .5, py = yy + .5;
          const double a = ((y[1] - y[2]) * (px - x[2]) +
                            (x[2] - x[1]) * (py - y[2])) / denom;
          const double b = ((y[2] - y[0]) * (px - x[2]) +
                            (x[0] - x[2]) * (py - y[2])) / denom;
          const double c = 1. - a - b;
          if (a < -1e-9 || b < -1e-9 || c < -1e-9) continue;
          const double zz = a * z[0] + b * z[1] + c * z[2];
          const size_t pixel = size_t(yy) * size + xx;
          if (zz < first[pixel] - epsilon && zz > second[pixel]) second[pixel] = zz;
        }
      }
    }

    for (size_t pixel = 0; pixel < pixels; ++pixel) {
      if (std::isfinite(second[pixel])) {
        depth2[pixel] = second[pixel];
        mask2[pixel] = 1;
      }
    }
    return 0;
  } catch (...) {
    return 1;
  }
}
