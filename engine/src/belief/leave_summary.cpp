#include "belief/leave_summary.h"

#include "belief/leave_query.h"
#include "belief/leave_sampler.h"
#include "util/assert.h"

#include <algorithm>

namespace scribblez::belief {

namespace {

LeaveSummary unmodelled_summary(const LeaveQuery& q) {
  RELEASE_ASSERT(q.length == 0 || q.length > kLeaveArraysMaxLength,
                 "an unmodelled leave of a length the table holds");
  LeaveSummary s;
  s.length = q.length;
  const int pool = q.leave_pool.size();
  if (q.length > 0 && pool > 0) {
    for (int t = 0; t < TILE_KINDS; ++t)
      s.expected[size_t(t)] = double(q.length) * q.leave_pool.count(Tile::of(t)) / pool;
  }
  return s;
}

}  // namespace

LeaveSummary summarize(const LeaveQuery& q, const LeaveParams& params, const LeaveSampler* belief) {
  if (!belief) return unmodelled_summary(q);
  const LeaveMoments m = belief->moments();
  LeaveSummary s;
  s.length = q.length;
  s.params = params;
  s.value_mean = m.value_mean;
  s.value_sd = m.value_sd;
  std::copy(m.expected.begin(), m.expected.end(), s.expected.begin());
  return s;
}

}  // namespace scribblez::belief
