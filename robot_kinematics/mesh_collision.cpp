// Double precision local-space BVH. Only the small C interface at the end crosses the ABI.
#include <eigen3/Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using V = Eigen::Vector3d;
using Transform = Eigen::Affine3d;
using Bounds = Eigen::AlignedBox3d;
using Pose = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

enum Kind { separate, touching, crossing, containment };
struct Hit {
    int kind, a, b;
    double point[3];
};

struct Face {
    V p[3], normal, center;
    double distance_error;
    int index;

    Face(const V& a, const V& b, const V& c, int i)
        : p{a,b,c}, normal((b-a).cross(c-a)), center((a+b+c)/3), index(i) {
        const double length = normal.norm();
        if (!(length > 0 && std::isfinite(length))) throw std::invalid_argument("triangle area");
        // The normalized cross product loses accuracy as the two edges become parallel.
        distance_error = 32*std::numeric_limits<double>::epsilon()*
                         ((b-a).norm()*(c-a).norm()/length);
        normal /= length;
    }

    Face transformed(const Transform& t) const {
        return {t*p[0], t*p[1], t*p[2], index};
    }
};

struct Node {
    V center, half;
    int begin, end, left = -1, right = -1;
    bool leaf() const { return left < 0; }
};

struct Mesh {
    std::vector<Face> faces;
    std::vector<Node> nodes;
    std::vector<int> representatives;
    bool closed = true;

    Mesh(const double* p, int n) {
        faces.reserve(n);
        for (int i=0; i<n; ++i, p+=9)
            faces.emplace_back(Eigen::Map<const V>(p), Eigen::Map<const V>(p+3), Eigen::Map<const V>(p+6), i);
        nodes.reserve(n);
        build(0, n);
        topology(n);
    }

    // Exact vertex equality preserves holes. A sample is needed per connected surface.
    void topology(int n) {
        std::map<std::array<double,3>,int> vertices;
        std::map<std::pair<int,int>,std::pair<int,int>> edges;
        std::vector<int> parent(n);
        std::iota(parent.begin(), parent.end(), 0);
        auto root = [&](int i) {
            while (i != parent[i]) i = parent[i] = parent[parent[i]];
            return i;
        };
        for (int i=0; i<n; ++i) {
            int v[3];
            for (int j=0; j<3; ++j) {
                const auto& p = faces[i].p[j];
                v[j] = vertices.emplace(std::array{p.x(), p.y(), p.z()}, int(vertices.size())).first->second;
            }
            for (int j=0; j<3; ++j) {
                auto& [first, count] = edges[std::minmax(v[j],v[(j+1)%3])];
                if (count++ == 0) first = i;
                else parent[root(i)] = root(first);
            }
        }
        for (const auto& edge : edges) if (edge.second.second != 2) closed = false;
        for (int i=0; i<n; ++i) if (parent[i] == i) representatives.push_back(i);
    }

    int build(int begin, int end) {
        Bounds box, centers;
        for (int i=begin; i<end; ++i) {
            for (const auto& p : faces[i].p) box.extend(p);
            centers.extend(faces[i].center);
        }
        int id = int(nodes.size());
        const V magnitude = box.min().cwiseAbs().cwiseMax(box.max().cwiseAbs());
        const V outward = 4*std::numeric_limits<double>::epsilon()*magnitude;
        nodes.push_back({box.center(), box.sizes()/2 + outward, begin, end});
        if (end-begin > 3) {
            int axis;
            centers.sizes().maxCoeff(&axis);
            int mid = begin+(end-begin)/2;
            std::nth_element(faces.begin()+begin, faces.begin()+mid, faces.begin()+end,
                [axis](const Face& a, const Face& b) { return a.center[axis] < b.center[axis]; });
            nodes[id].left = build(begin, mid);
            nodes[id].right = build(mid, end);
        }
        return id;
    }
};

// The double filter can only reject. Rounded unit normals must never choose a
// section endpoint, since an error in plane distance is amplified by 1/sin(angle).
bool beyond_plane(const Face& f, const Face& plane, double eps) {
    bool above = true, below = true;
    for (const V& point : f.p) {
        const V delta = point-plane.p[0];
        const double error = eps + plane.distance_error*delta.cwiseAbs().sum();
        const double d = plane.normal.dot(delta);
        above &= d > error;
        below &= d < -error;
    }
    return above || below;
}

using Wide = __float128;
using W = Eigen::Matrix<Wide,3,1>;

struct Slice {
    W points[3];
    int count = 0;
    bool straddles;

    Slice(const Face& f, const Face& plane, Wide eps) {
        const W a = plane.p[0].cast<Wide>();
        const W n = (plane.p[1].cast<Wide>()-a).cross(plane.p[2].cast<Wide>()-a);
        Wide d[3];
        for (int i=0; i<3; ++i) {
            const V& p = f.p[i];
            d[i] = (p == plane.p[0] || p == plane.p[1] || p == plane.p[2]) ? 0 : n.dot(p.cast<Wide>()-a);
        }
        const auto [low, high] = std::minmax({d[0],d[1],d[2]});
        straddles = low < 0 && high > 0;
        const Wide band2 = eps*eps*n.squaredNorm();
        for (int i=0; i<3; ++i) {
            const int j = (i+1)%3;
            const W p = f.p[i].cast<Wide>();
            if (straddles) {
                if (d[i] == 0) points[count++] = p;
                if ((d[i] > 0 && d[j] < 0) || (d[j] > 0 && d[i] < 0))
                    points[count++] = (d[i]*f.p[j].cast<Wide>() - d[j]*p)/(d[i]-d[j]);
            } else if (d[i]*d[i] <= band2) points[count++] = p;
        }
    }
};

V closest(const V& p, const V& a, const V& b) {
    const V d = b-a;
    return a + d*std::clamp((p-a).dot(d)/d.squaredNorm(), 0., 1.);
}

bool clip_edge(const V& p, const V& q, const Face& f, double eps, V& point) {
    // An exact shared endpoint already proves contact, even if an oblique normal rounds outward.
    for (const V& vertex : f.p) {
        if (p == vertex || q == vertex) { point = vertex; return true; }
    }
    double lo = 0, hi = 1;
    for (int i=0; i<3; ++i) {
        const V inward = f.normal.cross(f.p[(i+1)%3]-f.p[i]).normalized();
        const double a = inward.dot(p-f.p[i]), b = inward.dot(q-f.p[i]);
        if (a < -eps && b < -eps) return false;
        if (a < 0 && b < 0) lo = 2;
        else if (a < 0) lo = std::max(lo, a/(a-b));
        else if (b < 0) hi = std::min(hi, a/(a-b));
    }
    if (lo <= hi) {
        point = p + (q-p)*((lo+hi)/2);
        return true;
    }
    // Expanding the half-planes alone would extend acute corners far beyond eps.
    const V u = q-p;
    for (int i=0; i<3; ++i) {
        const V& a = f.p[i];
        const V& b = f.p[(i+1)%3];
        for (const V* x : {&p,&q}) {
            if ((*x-closest(*x,a,b)).squaredNorm() <= eps*eps) { point = *x; return true; }
        }
        if (u.squaredNorm() == 0) continue;
        point = closest(a,p,q);
        if ((a-point).squaredNorm() <= eps*eps) return true;
        const V v = b-a, n = u.cross(v);
        const double den = n.squaredNorm();
        if (den == 0) continue;
        const double s = (a-p).cross(v).dot(n)/den;
        if (s <= 0 || s >= 1) continue;
        point = p + s*u;
        if ((point-closest(point,a,b)).squaredNorm() <= eps*eps) return true;
    }
    return false;
}

Kind intersect(const Face& a, const Face& b, double eps, V& point) {
    if (beyond_plane(a,b,eps) || beyond_plane(b,a,eps)) return separate;
    Slice sa(a,b,eps);
    if (!sa.count) return separate;
    Slice sb(b,a,eps);
    if (!sb.count) return separate;
    if (sa.straddles && sb.straddles) {
        // Keep the section and projection in the same precision, without normalizing a tiny axis.
        const W axis = sa.points[1]-sa.points[0];
        const Wide len2 = axis.squaredNorm();
        const Wide p = axis.dot(sb.points[0]-sa.points[0]);
        const Wide q = axis.dot(sb.points[1]-sa.points[0]);
        const Wide lo = std::max(Wide(0),std::min(p,q)), hi = std::min(len2,std::max(p,q));
        const bool resolved = (hi-lo)*(hi-lo) > Wide(eps)*eps*len2;
        if (hi < lo && resolved) return separate;
        point = (sa.points[0] + axis*(len2 ? (lo+hi)/(2*len2) : 0)).cast<double>();
        return hi > lo && resolved ? crossing : touching;
    }
    if (sa.count < 3 && clip_edge(sa.points[0].cast<double>(),sa.points[sa.count-1].cast<double>(),b,eps,point))
        return touching;
    if (sb.count < 3 && clip_edge(sb.points[0].cast<double>(),sb.points[sb.count-1].cast<double>(),a,eps,point))
        return touching;
    for (int i=0; i<3; ++i) {
        if ((sa.count == 3 && clip_edge(a.p[i],a.p[(i+1)%3],b,eps,point)) ||
            (sb.count == 3 && clip_edge(b.p[i],b.p[(i+1)%3],a,eps,point))) return touching;
    }
    return separate;
}

// A half-open XY projection assigns a shared edge to just one adjacent triangle
// for a transverse +Z ray, or zero/two for a tangent, regardless of winding.
bool ray_hits(const Face& f, const V& p) {
    long double height = 0;
    int side = 0;
    for (int i=0; i<3; ++i) {
        const auto& a = f.p[i];
        const auto& b = f.p[(i+1)%3];
        const long double ax = a.x()-p.x(), ay = a.y()-p.y(), bx = b.x()-p.x(), by = b.y()-p.y();
        const long double w = ax*by-ay*bx;
        const bool forward = a.y() < b.y() || (a.y() == b.y() && a.x() < b.x());
        const int sign = (w > 0 || (w == 0 && forward)) ? 1 : -1;
        if (side && side != sign) return false;
        side = sign;
        height += w*(f.p[(i+2)%3].z()-p.z());
    }
    return side*height > 0;
}

enum RayResult { outside, inside, boundary };

RayResult parity(const Mesh& mesh, int id, const V& p, double eps) {
    const auto& node = mesh.nodes[id];
    const V d = p-node.center;
    if (std::abs(d.x()) > node.half.x()+eps || std::abs(d.y()) > node.half.y()+eps ||
        d.z() > node.half.z()+eps) return outside;
    if (!node.leaf()) {
        const auto l = parity(mesh,node.left,p,eps);
        if (l == boundary) return boundary;
        const auto r = parity(mesh,node.right,p,eps);
        return r == boundary ? boundary : (r == l ? outside : inside);
    }
    bool odd = false;
    for (int i=node.begin; i<node.end; ++i) {
        const auto& f = mesh.faces[i];
        const double dist = f.normal.dot(f.p[0]-p);
        V tmp;
        if (std::abs(dist) <= eps && clip_edge(p,p,f,eps,tmp)) return boundary;
        if (ray_hits(f,p)) odd = !odd;
    }
    return odd ? inside : outside;
}

bool strictly_inside(const Mesh& mesh, const V& p, double eps) {
    const auto& box = mesh.nodes.front();
    if (!mesh.closed || ((p-box.center).cwiseAbs()-box.half).maxCoeff() >= -eps) return false;
    return parity(mesh,0,p,eps) == inside;
}

struct Query {
    const Mesh& a;
    const Mesh& b;
    Transform ab, ba;
    Eigen::Matrix3d abs_ab, abs_ba;
    double eps, box_eps;
    Hit hit{separate,-1,-1,{}};

    Query(const Mesh& a, const Mesh& b, const Transform& wa, const Transform& wb, double eps)
        : a(a), b(b), ab(wa.inverse()*wb), ba(wb.inverse()*wa),
          abs_ab(ab.linear().cwiseAbs()), abs_ba(ba.linear().cwiseAbs()), eps(eps) {
        if (wa.matrix() == wb.matrix()) {
            ab.setIdentity();
            ba.setIdentity();
            abs_ab.setIdentity();
            abs_ba.setIdentity();
        }
        // Cover the roundoff of relative transforms, extent projection and center subtraction.
        // This guard is only for node pruning; the triangle predicate still receives eps.
        const auto scale = [](const Node& n) { return (n.center.cwiseAbs()+n.half).sum(); };
        box_eps = eps + 64*std::numeric_limits<double>::epsilon()*
                  (scale(a.nodes[0])+scale(b.nodes[0])+wa.translation().cwiseAbs().sum()+
                   wb.translation().cwiseAbs().sum());
    }

    bool enclosed(const Face& f, bool from_a) {
        const V p = from_a ? f.center : ab*f.center;
        if (!(from_a ? strictly_inside(b,ba*p,eps) : strictly_inside(a,p,eps))) return false;
        hit = {containment,from_a ? f.index : -1,from_a ? -1 : f.index,{p.x(),p.y(),p.z()}};
        return true;
    }

    bool through_edge(const Face& guest, const Face& host, const V& point, bool from_a) {
        const Mesh& shell = from_a ? b : a;
        if (!shell.closed) return false;
        // A cut along a shared diagonal straddles neither incident host triangle.
        // Probe on the guest plane and require a real sample inside the closed shell.
        const V tangent = host.normal - guest.normal.dot(host.normal)*guest.normal;
        const double denom = tangent.squaredNorm();
        if (denom < 1e-20) return false;
        const V on_face = point - guest.normal.dot(point-guest.p[0])*guest.normal;
        const double step = std::max(2*eps, 1e-13*(1+on_face.norm())) / denom;
        for (double d : {step,-step}) {
            const V p = on_face + d*tangent;
            V tmp;
            if (clip_edge(p,p,guest,0,tmp) && strictly_inside(shell,from_a ? ba*p : p,eps)) {
                hit = {containment,from_a ? guest.index : -1,from_a ? -1 : guest.index,{p.x(),p.y(),p.z()}};
                return true;
            }
        }
        return false;
    }

    bool same_interior(const Face& f, const Face& g) {
        if (!a.closed || !b.closed || f.normal.cross(g.normal).squaredNorm() > 1e-20) return false;
        // Coincident closed surfaces have no surface sample strictly inside the other.
        const double step = std::max(2*eps, 1e-13*(1+f.center.norm()));
        for (double d : {step,-step}) {
            const V p = f.center + d*f.normal;
            if (strictly_inside(a,p,eps) && strictly_inside(b,ba*p,eps)) {
                hit = {containment,f.index,g.index,{p.x(),p.y(),p.z()}};
                return true;
            }
        }
        return false;
    }

    void run() {
        if (visit(0,0)) return;
        if (b.closed) for (int i : a.representatives) if (enclosed(a.faces[i],true)) return;
        if (a.closed) for (int i : b.representatives) if (enclosed(b.faces[i],false)) return;
    }

    bool visit(int i, int j) {
        const auto& x = a.nodes[i];
        const auto& y = b.nodes[j];
        if (((ab*y.center-x.center).cwiseAbs()-x.half-abs_ab*y.half).maxCoeff() > box_eps ||
            ((ba*x.center-y.center).cwiseAbs()-y.half-abs_ba*x.half).maxCoeff() > box_eps) return false;
        if (!x.leaf() && (y.leaf() || x.half.squaredNorm() >= y.half.squaredNorm()))
            return visit(x.left,j) || visit(x.right,j);
        if (!y.leaf()) return visit(i,y.left) || visit(i,y.right);
        for (int k=y.begin; k<y.end; ++k) {
            const Face g = b.faces[k].transformed(ab);
            for (int l=x.begin; l<x.end; ++l) {
                const Face& f = a.faces[l];
                V point;
                auto kind = intersect(f,g,eps,point);
                // Aligned faces can overlap volumes without any pair strictly straddling.
                if (kind == touching && hit.kind != containment &&
                    (enclosed(f,true) || enclosed(b.faces[k],false) || same_interior(f,g) ||
                     through_edge(f,g,point,true) || through_edge(g,f,point,false))) continue;
                if (kind == crossing || (kind == touching && hit.kind == separate)) {
                    hit = {kind,f.index,g.index,{point.x(),point.y(),point.z()}};
                    if (kind == crossing) return true;
                }
            }
        }
        return false;
    }
};
} // namespace

extern "C" void* mesh_build(const double* data, int n, int* closed) noexcept {
    try {
        auto mesh = std::make_unique<Mesh>(data,n);
        *closed = mesh->closed;
        return mesh.release();
    } catch (const std::invalid_argument&) {
        *closed = -1;
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

extern "C" void mesh_free(Mesh* mesh) noexcept { delete mesh; }

extern "C" int mesh_query(const Mesh* a, const double* A, int step_a,
                          const Mesh* b, const double* B, int step_b,
                          size_t count, double eps, Hit* out) noexcept {
    try {
        for (size_t i=0; i<count; ++i, A+=16*step_a, B+=16*step_b) {
            const Transform wa{Eigen::Map<const Pose>(A)}, wb{Eigen::Map<const Pose>(B)};
            Query query(*a,*b,wa,wb,eps);
            query.run();
            out[i] = query.hit;
            if (out[i].kind) {
                Eigen::Map<V> point(out[i].point);
                point = wa * V(point);
            }
        }
        return 0;
    } catch (...) {
        return -1;
    }
}
