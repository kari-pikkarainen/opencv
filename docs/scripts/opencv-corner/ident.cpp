// Print one hash per corner-function output so two OpenCV builds can be compared with diff.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features.hpp>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>
using namespace cv;

static uint64_t fnv(const Mat& m) {
    Mat c = m.isContinuous() ? m : m.clone();
    const uint8_t* p = c.data; size_t n = c.total() * c.elemSize();
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static Point2f tie() {
    Mat img(282, 515, CV_8U, Scalar(0));
    rectangle(img, Rect(506, 134, 7, 7), Scalar(7), -1);
    std::vector<Point2f> c;
    goodFeaturesToTrack(img, c, 1, 0.01, 10, noArray(), 3, true);
    return c[0];
}

int main() {
    printf("cpu: %s\n", getCPUFeaturesLine().c_str());
    RNG rng(7);
    Mat big(2200, 3900, CV_8U); rng.fill(big, RNG::UNIFORM, 0, 256); GaussianBlur(big, big, Size(3, 3), 1);
    for (int i = 0; i < 300; i++)
        rectangle(big, Rect(rng.uniform(0, 3800), rng.uniform(0, 2100), rng.uniform(4, 90), rng.uniform(4, 90)), Scalar(rng.uniform(0, 256)), -1);
    Mat bigf; big.convertTo(bigf, CV_32F, 1 / 255.);
    int n = 0;
    for (int threads : {-1, 0}) {
        setNumThreads(threads);
        for (int w : {640, 648, 1024, 1920, 1928, 1960, 3840})
        for (int off : {0, 5})
        for (int b : {(int)BORDER_REPLICATE, (int)BORDER_REFLECT, (int)BORDER_REFLECT_101, (int)BORDER_CONSTANT})
        for (int iso : {0, (int)BORDER_ISOLATED})
        for (int bs : {3, 5})
        for (int ks : {3, -1})
        for (int d = 0; d < 2; d++) {
            if (b == BORDER_CONSTANT && !iso) continue;
            int h = w == 3840 ? 2160 : 600;
            Mat src = (d ? bigf : big)(Rect(off, off, w, h)), a, hr, e;
            cornerMinEigenVal(src, a, bs, ks, b | iso);
            cornerHarris(src, hr, bs, ks, 0.04, b | iso);
            cornerEigenValsAndVecs(src, e, bs, ks, b | iso);
            printf("t%d w%d o%d b%d i%d bs%d k%d d%d %016llx %016llx %016llx\n", threads, w, off, b, iso, bs, ks, d,
                   (unsigned long long)fnv(a), (unsigned long long)fnv(hr), (unsigned long long)fnv(e));
            n++;
        }
        for (int w : {640, 1920, 1928, 3840}) for (int harris = 0; harris < 2; harris++) {
            std::vector<Point2f> c;
            goodFeaturesToTrack(big(Rect(0, 0, w, w * 9 / 16)), c, 500, 0.01, 10, noArray(), 3, harris);
            printf("t%d gftt w%d harris%d %016llx\n", threads, w, harris, (unsigned long long)fnv(Mat(c).reshape(1)));
        }
    }
    setNumThreads(-1);
    int same = 0; std::mutex m; std::vector<std::thread> ts; Point2f ref = tie();
    for (int t = 0; t < 4; t++) ts.emplace_back([&] { for (int i = 0; i < 25; i++) { Point2f q = tie(); std::lock_guard<std::mutex> g(m); same += q == ref; } });
    for (auto& t : ts) t.join();
    printf("tie (%.0f,%.0f); concurrent calls equal to it: %d/100\n", ref.x, ref.y, same);
    fprintf(stderr, "%d configs\n", n);
}
