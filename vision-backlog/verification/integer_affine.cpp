// Back-substitute fixed-point linear forms. Python validates dimensions and the
// input magnitude cap. Products and sums use 128-bit signed integer arithmetic.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

using I = int64_t;
using W = __int128_t;
constexpr I Q = I(1) << 36;
constexpr I cap = I(1) << 51;

static W ceil_units(W v) {
    return v / Q + (v % Q > 0);
}

static bool store(W v, I &dest) {
    if (v <= -cap || v >= cap) return false;
    dest = static_cast<I>(v);
    return true;
}

// If raw/Q is not an integer, truncating the parent coefficient changes it
// by less than one grid unit. M bounds the absolute value of that parent.
static bool quantize(W raw, I magnitude, W &rounding, I &dest) {
    if (raw % Q != 0) rounding += magnitude;
    return store(raw / Q, dest);
}

extern "C" int element(I n, const I *a, const I *s, const I *b,
                       const I *err, const I *mag, I *dest, I *gain) {
    W cost = 0, rounding = 0;
    for (I j = 0; j < n; ++j) {
        const I k = a[j];
        cost += W(k)*b[j] + W(k < 0 ? -k : k)*err[j];
        if (!quantize(W(k)*s[j],mag[j],rounding,dest[j])) return 1;
    }
    return !store(ceil_units(cost+rounding),*gain);
}

extern "C" int affine(const I *shape, const I *weights, const I *bias,
                      const I *err, const I *a, const I *mag, I *dest, I *gain) {
    const I ni=shape[0], h=shape[1], w=shape[2], no=shape[3], oh=shape[4], ow=shape[5],
            kh=shape[6],kw=shape[7], sy=shape[8],sx=shape[9],pt=shape[10],pl=shape[11];
    std::vector<W> raw(ni*h*w, 0);
    W cost=0, rounding=0;
    for (I o=0;o<no;++o) {
        for (I y=0;y<oh;++y) for (I x=0;x<ow;++x) {
            const I aj=a[(o*oh+y)*ow+x];
            if (aj==0) continue;
            cost += W(aj)*bias[o] + W(aj<0 ? -aj:aj)*err[o];
            for (I i=0;i<ni;++i) for (I ky=0;ky<kh;++ky) {
                const I iy=y*sy-pt+ky;
                if (iy<0 || iy>=h) continue;
                const I base=((o*ni+i)*kh+ky)*kw;
                for (I kx=0;kx<kw;++kx) {
                    const I ix=x*sx-pl+kx;
                    if (ix>=0 && ix<w) raw[(i*h+iy)*w+ix] += W(aj)*weights[base+kx];
                }
            }
        }
    }
    for (I i=0;i<ni*h*w;++i) if (!quantize(raw[i],mag[i],rounding,dest[i])) return 1;
    return !store(ceil_units(cost+rounding),*gain);
}
