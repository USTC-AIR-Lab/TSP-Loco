#pragma once

#include <stdexcept>

// Release integration: one coordinator for both manual and AUTO operation.
// Model indices are zero based; -2 is reserved for the recovery policy.
class RecoveryState {
public:
    explicit RecoveryState(double hold_seconds = 1.0) : hold_seconds_(hold_seconds) {
        if (hold_seconds < 0.0) throw std::invalid_argument("Negative recovery hold time");
    }

    void requestModel(int model_index) { requested_model_ = model_index; }

    int update(bool fallen, bool enabled, double now_seconds) {
        if (!enabled) {
            recovering_ = false;
            stable_since_ = -1.0;
            return requested_model_;
        }
        if (fallen) {
            recovering_ = true;
            stable_since_ = -1.0;
        } else if (recovering_) {
            if (stable_since_ < 0.0 || now_seconds < stable_since_) stable_since_ = now_seconds;
            if (now_seconds - stable_since_ >= hold_seconds_) {
                recovering_ = false;
                stable_since_ = -1.0;
            }
        }
        return recovering_ ? -2 : requested_model_;
    }

    bool recovering() const { return recovering_; }

private:
    double hold_seconds_;
    double stable_since_ = -1.0;
    bool recovering_ = false;
    int requested_model_ = 0;
};
