// Exact triangle self-intersection counter using CGAL Polygon Mesh Processing.
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Surface_mesh.h>

#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace PMP = CGAL::Polygon_mesh_processing;
using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = Kernel::Point_3;
using Mesh = CGAL::Surface_mesh<Point>;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: cgal_self_intersections mesh.off\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  std::string magic;
  std::size_t vertex_count = 0, face_count = 0, edge_count = 0;
  if (!(input >> magic >> vertex_count >> face_count >> edge_count) || magic != "OFF") {
    std::cerr << "expected triangular OFF input\n";
    return 2;
  }
  Mesh mesh;
  std::vector<Mesh::Vertex_index> vertices;
  vertices.reserve(vertex_count);
  for (std::size_t index = 0; index < vertex_count; ++index) {
    double x = 0, y = 0, z = 0;
    if (!(input >> x >> y >> z)) return 2;
    vertices.push_back(mesh.add_vertex(Point(x, y, z)));
  }
  for (std::size_t index = 0; index < face_count; ++index) {
    std::size_t corners = 0, a = 0, b = 0, c = 0;
    if (!(input >> corners >> a >> b >> c) || corners != 3 || a >= vertex_count ||
        b >= vertex_count || c >= vertex_count) return 2;
    if (mesh.add_face(vertices[a], vertices[b], vertices[c]) == Mesh::null_face()) {
      std::cerr << "invalid or duplicate face\n";
      return 2;
    }
  }
  std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> pairs;
  PMP::self_intersections(mesh, std::back_inserter(pairs));
  std::cout << "{\"vertices\":" << vertex_count << ",\"faces\":" << face_count
            << ",\"intersection_pairs\":" << pairs.size() << "}\n";
  return 0;
}
