// 工作站离线可视化。只做投影、光照和深度测试，关节与网格位姿由 URDF FK 提供。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
struct Vec {
    float x, y, z;
    Vec operator-(Vec b) const { return {x-b.x, y-b.y, z-b.z}; }
    Vec operator+(Vec b) const { return {x+b.x, y+b.y, z+b.z}; }
    Vec operator*(float f) const { return {x*f, y*f, z*f}; }
    float dot(Vec b) const { return x*b.x + y*b.y + z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y, z*b.x-x*b.z, x*b.y-y*b.x}; }
    Vec unit() const { return *this * (1.f / std::sqrt(std::max(1e-20f, dot(*this)))); }
};

struct Triangle { int32_t a,b,c; };
struct Mesh {
    std::vector<Vec> points;
    std::vector<Triangle> triangles;
    Vec color;
};

std::vector<Mesh> scene;
float clip(float x) { return std::clamp(x, 0.f, 1.f); }

struct View {
    int width, height;
    Vec eye, right, up, front;
    float zoom;
    std::vector<float> z;
    uint8_t *rgb;

    Vec project(Vec p) const {
        Vec d = p-eye;
        float depth = 1.f/d.dot(front);
        return {width*.5f + zoom*depth*d.dot(right), height*.5f - zoom*depth*d.dot(up), depth};
    }

    void draw(Vec a, Vec b, Vec c, Vec color) {
        const Vec ab=b-a, ac=c-a;
        const float area=ab.x*ac.y-ab.y*ac.x;
        if (std::abs(area)<1.e-7f) return;
        const int left=std::max(0,int(std::min({a.x,b.x,c.x})));
        const int right=std::min(width-1,int(std::max({a.x,b.x,c.x})));
        const int top=std::max(0,int(std::min({a.y,b.y,c.y})));
        const int bottom=std::min(height-1,int(std::max({a.y,b.y,c.y})));
        const float du=ac.y/area, dv=-ab.y/area;
        for (int y=top; y<=bottom; ++y) {
            float u=du*(left+.5f-a.x)-(ac.x/area)*(y+.5f-a.y);
            float v=dv*(left+.5f-a.x)+(ab.x/area)*(y+.5f-a.y);
            for (int x=left; x<=right; ++x,u+=du,v+=dv) {
                if (u<-.00001f || v<-.00001f || u+v>1.00001f) continue;
                const float depth=a.z+u*ab.z+v*ac.z;
                const int i=y*width+x;
                if (depth<=z[i]) continue;
                z[i]=depth;
                rgb[3*i]=std::min(255.f,color.x);
                rgb[3*i+1]=std::min(255.f,color.y);
                rgb[3*i+2]=std::min(255.f,color.z);
            }
        }
    }
};
}

extern "C" void add_mesh(int n, const Vec* points, int count, const Triangle* faces, const Vec* color) {
    scene.push_back({{points,points+n},{faces,faces+count},*color});
}

extern "C" void render(int w,int h,const float* poses,const Vec* target,const Vec* view,
                       float span,uint8_t* rgb) {
    const Vec outward=view->unit();
    const Vec right=Vec{0,0,1}.cross(outward).unit();
    const Vec light=Vec{.42f,-.57f,1.f}.unit(), fill=Vec{-.7f,.4f,.6f}.unit();
    const Vec halfway=(light+outward).unit();
    View camera{w,h,*target+outward*3.f,right,outward.cross(right),outward*(-1.f),
                h*3.f/span,std::vector<float>(w*h),rgb};
    for (auto const& mesh:scene) {
        const float *m=poses;
        poses+=16;
        std::vector<Vec> world(mesh.points.size()), screen(mesh.points.size());
        for (size_t i=0;i<mesh.points.size();++i) {
            const Vec v=mesh.points[i];
            world[i]={m[0]*v.x+m[1]*v.y+m[2]*v.z+m[3],m[4]*v.x+m[5]*v.y+m[6]*v.z+m[7],
                      m[8]*v.x+m[9]*v.y+m[10]*v.z+m[11]};
            screen[i]=camera.project(world[i]);
        }
        for (const auto& f:mesh.triangles) {
            const Vec a=screen[f.a], b=screen[f.b], c=screen[f.c];
            if (std::min({a.z,b.z,c.z})<=0.f || std::min({a.x,b.x,c.x})>=w ||
                std::min({a.y,b.y,c.y})>=h || std::max({a.x,b.x,c.x})<0 || std::max({a.y,b.y,c.y})<0) continue;
            const Vec p=world[f.a];
            Vec normal=(world[f.b]-p).cross(world[f.c]-p).unit();
            if (normal.dot(camera.eye-p)<0) normal=normal*(-1);
            const float diffuse=.40f+.43f*clip(normal.dot(light))+.18f*clip(normal.dot(fill))+.06f*normal.z;
            const float spec=35.f*std::pow(clip(normal.dot(halfway)),24.f);
            const float rim=12.f*std::pow(1.f-clip(normal.dot(outward)),3.f);
            camera.draw(a,b,c,mesh.color*diffuse+Vec{1.f,1.f,1.f}*(spec+rim));
        }
    }
    // 在深度断点上加淡轮廓，便于分辨交叠的手臂。
    for (int y=2;y<h-2;++y) for (int x=2;x<w-2;++x) {
        const int i=y*w+x;
        const float d=camera.z[i];
        if (!d) continue;
        float occ=0;
        for (int j:{-2,2,-2*w,2*w}) occ+=clip(140.f*(camera.z[i+j]-d)-.15f);
        for (int k=0;k<3;++k) rgb[3*i+k]*=(1.f-.12f*occ);
    }
}
