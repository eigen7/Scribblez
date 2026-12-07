#include "lexicon/word_map.h"

namespace scribblez {

inline void BitRack::add_letter(int letter, int n) { half(letter) += uint64_t(n) << shift(letter); }

inline bool WordMapMissFilter::may_contain(uint64_t linear_hash) const {
  const uint64_t bits = word_bits(linear_hash);
  return (words_[linear_hash >> shift_] & bits) == bits;
}

inline uint64_t WordMapMissFilter::word_bits(uint64_t linear_hash) const {
  const uint64_t below_word_index = linear_hash << (64 - shift_);
  const uint64_t first = below_word_index >> 58;
  const uint64_t second = (below_word_index << 6) >> 58;
  return (1ULL << first) | (1ULL << second);
}

inline WordMap::WordList WordMap::lookup(int length, const BitRack& key) const {
  if (length < 2 || length > kMaxLen) return {};
  const PerLength& pl = by_len_[length];
  if (pl.slots.empty()) return {};
  const uint64_t h = key.linear_hash();
  if (!pl.filter.may_contain(h)) return {};
  uint64_t i = BitRack::mix(h) & pl.mask;
  while (pl.slots[i].count != 0) {
    const Slot& s = pl.slots[i];
    if (s.key == key) {
      return WordList{&pl.words[size_t(s.word_start) * length], int(s.count)};
    }
    i = (i + 1) & pl.mask;
  }
  return {};
}

}  // namespace scribblez
