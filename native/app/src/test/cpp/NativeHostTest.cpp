// Host-side checks of the OpenCV-free pieces of logo removal. Built and run by the nativeHostTest Gradle task.
#include "CompletionSource.hpp"
#include "MatchPath.hpp"
#include "OcrFailClosedPolicy.hpp"
#include "ResidentSearchCore.hpp"
#include "SampleFootprint.hpp"

#include <string>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

constexpr float kNone = std::numeric_limits<float>::infinity();

// A covered frame with no usable source in the middle of a run must not throw away the choices on either side.
void gapKeepsBothSides() {
    const int columns = 6;
    // Rows 0-1 fit sources 2, 3 best; row 2 has none; rows 3-4 fit 4, 5 best.
    std::vector<float> cost = {
        9, 9, 1, 9, 9, 9,
        9, 9, 9, 1, 9, 9,
        kNone, kNone, kNone, kNone, kNone, kNone,
        9, 9, 9, 9, 1, 9,
        9, 9, 9, 9, 9, 1,
    };
    const std::vector<bool> continues = {false, true, true, true, true};
    const std::vector<int> choice = memeget::matchPath(cost, 5, columns, continues, 6.0f);
    expect(choice[0] == 2 && choice[1] == 3, "the run before the gap keeps its sources");
    expect(choice[2] == -1, "the frame with no source gets none");
    expect(choice[3] == 4 && choice[4] == 5, "the run after the gap keeps its sources");
}

// Playing a source forward is preferred to a slightly better jump; a clearly better one wins.
void playsForwardUnlessClearlyBetter() {
    const int columns = 10;
    std::vector<float> cost(3 * columns, 5.0f);
    cost[0 * columns + 2] = 1;          // row 0: source 2
    cost[1 * columns + 3] = 2;          // row 1: continuing to 3 costs 2
    cost[1 * columns + 8] = 1;          // ... a jump to 8 is only a little better
    cost[2 * columns + 4] = 2;
    std::vector<int> choice = memeget::matchPath(cost, 3, columns, {false, true, true}, 6.0f);
    expect(choice[0] == 2 && choice[1] == 3 && choice[2] == 4, "keeps playing forward over a small gain");

    cost[2 * columns + 9] = 0;          // row 2: source 9 now fits far better than 4 ...
    cost[2 * columns + 4] = 30;         // ... and 4 fits badly
    choice = memeget::matchPath(cost, 3, columns, {false, true, true}, 6.0f);
    expect(choice[2] != 4, "jumps when another source fits clearly better");
}

// A run broken by a shot change starts afresh instead of being forced to continue.
void shotChangeStartsAfresh() {
    const int columns = 4;
    std::vector<float> cost = {
        1, 9, 9, 9,
        9, 9, 9, 1,
    };
    const std::vector<int> choice = memeget::matchPath(cost, 2, columns, {false, false}, 100.0f);
    expect(choice[0] == 0 && choice[1] == 3, "each shot picks its own best source");
}

// A bicubic read touches a 4x4 block: a fractional position beside the covered area reads into it.
void footprintSeesTheWholeRead() {
    const int w = 16;
    const int h = 16;
    std::vector<uint8_t> hole(w * h, 0);
    for (int y = 4; y < 12; ++y) {
        for (int x = 8; x < 12; ++x) hole[y * w + x] = 1;
    }
    expect(!memeget::footprintClear(hole.data(), w, h, 6.5f, 6.0f), "a fraction beside the hole reads into it");
    expect(memeget::footprintClear(hole.data(), w, h, 7.0f, 6.0f), "a whole pixel beside it does not");
    expect(memeget::footprintClear(hole.data(), w, h, 5.5f, 6.0f), "two pixels away is clear");
    expect(!memeget::footprintClear(hole.data(), w, h, 9.0f, 2.5f), "vertical fractions count too");
    expect(memeget::footprintClear(nullptr, w, h, 9.0f, 6.0f), "nothing covered is always clear");
}

// The camera pass offers nearer per-pixel sources only to open pixels: a frame taken whole from a distant frame
// keeps that source, while a long flow chain in an unmatched frame gives way to the nearer one.
void cameraPassKeepsWholeFrameMatches() {
    using memeget::Source;
    const Source distant{50, 160, 160, 50, 1};
    const Source nearer{3, 160, 160, 3, 1};
    auto run = [&](bool matched, Source* sources, int count) {
        std::vector<int> open;
        std::vector<std::pair<int, Source>> setAside;
        memeget::planCameraPass(sources, count, matched, 3, open, setAside);
        for (int i : open) {
            if (memeget::better(nearer, sources[i])) sources[i] = nearer;
        }
        for (const auto& [i, kept] : setAside) {
            if (memeget::better(kept, sources[i])) sources[i] = kept;
        }
    };
    Source matchedFrame[3] = {distant, distant, Source{}};
    run(true, matchedFrame, 3);
    expect(matchedFrame[0].frame == 50 && matchedFrame[1].frame == 50, "a whole-frame match keeps its distant source");
    expect(matchedFrame[2].frame == 3, "a matched frame's unfilled pixel still gets a camera source");

    Source flowFrame[1] = {distant};
    run(false, flowFrame, 1);
    expect(flowFrame[0].frame == 3, "a long flow chain gives way to a nearer camera source");
}

// A repeated frame is told by colour: equal brightness in another hue is a different picture, and pixels under the
// skip mask (the logo and the band around it) don't count.
void repeatsAreToldByColour() {
    // Reddish and greenish grey of the same brightness (0.299 R + 0.587 G + 0.114 B = 129.9 for both).
    const uint8_t reddish[3] = {200, 100, 100};
    const uint8_t greenish[3] = {100, 151, 100};
    std::vector<uint8_t> a(4 * 3), b(4 * 3);
    for (int i = 0; i < 4; ++i) {
        for (int c = 0; c < 3; ++c) {
            a[i * 3 + c] = reddish[c];
            b[i * 3 + c] = greenish[c];
        }
    }
    const std::vector<uint8_t> none(4, 0);
    expect(memeget::colourDifference(a.data(), b.data(), none.data(), 4) > 30.0f,
           "equal brightness in another colour is not a repeat");
    std::vector<uint8_t> same = a;
    same[0] = 0;                        // only a skipped pixel differs
    const std::vector<uint8_t> skipFirst = {1, 0, 0, 0};
    expect(memeget::colourDifference(a.data(), same.data(), skipFirst.data(), 4) == 0.0f,
           "skipped pixels don't count");
    const std::vector<uint8_t> all(4, 1);
    expect(std::isinf(memeget::colourDifference(a.data(), b.data(), all.data(), 4)),
           "nothing left to compare is never a repeat");
}

void ocrFailClosedPolicyGuardsErrorsWithoutAbortingPartialSuccess() {
    bool threwEmpty = false;
    try {
        memeget::requireOcrImageReadable(true);
    } catch (const std::runtime_error& e) {
        threwEmpty = std::string(e.what()) == "Failed to read image for OCR";
    }
    expect(threwEmpty, "empty OCR image throws clean message without leaking file path");

    bool threwCancel = false;
    try {
        memeget::requireOcrNotCancelled(true);
    } catch (const std::runtime_error&) {
        threwCancel = true;
    }
    expect(threwCancel, "cancelled OCR throws so partial/empty regions are never cached");

    // Single malformed box among valid boxes must not abort indexing of the whole meme.
    bool threwPartial = false;
    try {
        memeget::requireOcrImageReadable(false);
        memeget::requireOcrNotCancelled(false);
        memeget::requireOcrBoxesSucceeded(3, 1);
        memeget::requireOcrBoxesSucceeded(0, 0);
    } catch (const std::runtime_error&) {
        threwPartial = true;
    }
    expect(!threwPartial, "partial box skip or true zero-box meme must succeed");

    // All attempted boxes failing CRNN must fail closed rather than caching empty [].
    bool threwAllFailed = false;
    try {
        memeget::requireOcrBoxesSucceeded(3, 3);
    } catch (const std::runtime_error&) {
        threwAllFailed = true;
    }
    expect(threwAllFailed, "all attempted CRNN boxes failing must throw");
}

float referenceHalfToFloat(uint32_t hbits) {
    uint32_t mant = hbits & 0x03ffu;
    uint32_t exp = hbits & 0x7c00u;
    if (exp == 0x7c00u) {
        exp = 0x3fc00u;
    } else if (exp != 0u) {
        exp += 0x1c000u;
        if (mant == 0u && exp > 0x1c400u) {
            const uint32_t bits = ((hbits & 0x8000u) << 16) | (exp << 13);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(float));
            return f;
        }
    } else if (mant != 0u) {
        exp = 0x1c400u;
        do {
            mant <<= 1;
            exp -= 0x400u;
        } while ((mant & 0x400u) == 0u);
        mant &= 0x3ffu;
    }
    const uint32_t bits = ((hbits & 0x8000u) << 16) | ((exp | mant) << 13);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void fp16BeDecodeMatchesEvery16BitPattern() {
    constexpr int kTotal = 65536;
    std::vector<uint8_t> src(kTotal * 2);
    for (int h = 0; h < kTotal; ++h) {
        src[h * 2] = static_cast<uint8_t>((h >> 8) & 0xff);
        src[h * 2 + 1] = static_cast<uint8_t>(h & 0xff);
    }
    std::vector<float> dst(kTotal, 0.0f);
    memeget::core::decodeFp16BeToFp32(src.data(), dst.data(), kTotal);
    bool allExact = true;
    for (int h = 0; h < kTotal; ++h) {
        const float expected = referenceHalfToFloat(static_cast<uint32_t>(h));
        uint32_t gotBits = 0, expBits = 0;
        std::memcpy(&gotBits, &dst[h], sizeof(float));
        std::memcpy(&expBits, &expected, sizeof(float));
        if (gotBits != expBits) {
            allExact = false;
            break;
        }
    }
    expect(allExact, "decodeFp16BeToFp32 matches reference bit-for-bit across all 65,536 fp16 values");
}

void cslsHubnessBatchMatchesScalar() {
    constexpr int kDim = 512;
    constexpr int kBank = 32;
    constexpr int kCount = 12;
    std::vector<float> bank(kBank * kDim);
    for (int i = 0; i < kBank * kDim; ++i) {
        bank[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.05f;
    }
    std::vector<float> imgs(kCount * kDim);
    for (int i = 0; i < kCount * kDim; ++i) {
        imgs[i] = std::cos(static_cast<float>(i) * 0.013f) * 0.05f;
    }
    std::vector<float> batch(kCount, -999.0f);
    memeget::core::computeCandidateCslsHubnessBatch(imgs.data(), kCount, bank.data(), kBank, kDim, 10, batch.data());
    bool allExact = true;
    for (int i = 0; i < kCount; ++i) {
        const float scalar = memeget::core::computeCandidateCslsHubness(
            imgs.data() + i * kDim, bank.data(), kBank, kDim, 10);
        uint32_t bBits = 0, sBits = 0;
        std::memcpy(&bBits, &batch[i], sizeof(float));
        std::memcpy(&sBits, &scalar, sizeof(float));
        if (bBits != sBits) {
            allExact = false;
            break;
        }
    }
    expect(allExact, "computeCandidateCslsHubnessBatch matches scalar bit-for-bit");
}

} // namespace

int main() {
    gapKeepsBothSides();
    playsForwardUnlessClearlyBetter();
    shotChangeStartsAfresh();
    footprintSeesTheWholeRead();
    cameraPassKeepsWholeFrameMatches();
    repeatsAreToldByColour();
    ocrFailClosedPolicyGuardsErrorsWithoutAbortingPartialSuccess();
    fp16BeDecodeMatchesEvery16BitPattern();
    cslsHubnessBatchMatchesScalar();
    if (failures == 0) std::printf("native host tests passed\n");
    return failures == 0 ? 0 : 1;
}
