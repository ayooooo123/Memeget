#pragma once

#include <stdexcept>

namespace memeget {

// Fail-closed OCR policy shared between ModelRunner::recognize and NativeHostTest so
// unreadable images, cancellations, and total CRNN failures never silently return empty []
// (which would be cached as "proved text-free"), while a single malformed CRNN crop box
// among valid boxes does not abort indexing of the whole meme.
inline void requireOcrImageReadable(bool isEmpty) {
    if (isEmpty) {
        throw std::runtime_error("Failed to read image for OCR");
    }
}

inline void requireOcrNotCancelled(bool cancelled) {
    if (cancelled) {
        throw std::runtime_error("OCR recognition cancelled");
    }
}

inline void requireOcrBoxesSucceeded(int attemptedBoxes, int failedBoxes) {
    if (attemptedBoxes > 0 && failedBoxes >= attemptedBoxes) {
        throw std::runtime_error("CRNN recognizer forward pass failed");
    }
}

} // namespace memeget
