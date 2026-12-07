#pragma once

// Anagram index ("word map", after MAGPIE's WMP): per word length, a hash map
// from a letter multiset to the dictionary words with exactly those letters.
// Move generation uses it instead of a GADDAG walk: a rack subset's anagrams
// come back as one contiguous, cache-friendly block. Keys hold no blanks; the
// move generator substitutes concrete letters before looking up.

#include "game/tile.h"

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace scribblez {

class Dictionary;

// A letter multiset packed 4 bits per letter (A..Z in nibbles 0..25), the word
// map's key: a rack subset plus the playthrough tiles, added together. No
// multiset exceeds one word (<= 15 letters), so no nibble overflows and two
// 64-bit adds union two multisets.
struct BitRack {
  uint64_t lo = 0;  // letters 0..15
  uint64_t hi = 0;  // letters 16..25

  bool operator==(const BitRack& o) const { return lo == o.lo && hi == o.hi; }
  BitRack operator+(const BitRack& o) const { return BitRack{lo + o.lo, hi + o.hi}; }
  bool empty() const { return lo == 0 && hi == 0; }
  int get(int letter) const { return (half(letter) >> shift(letter)) & 0xF; }

  void add_letter(int letter, int n = 1);
  // Multiplicative (Fibonacci) hash: linear in the two halves, so it costs two
  // independent multiplies. A product's low bits see only the factors' low
  // bits, so only its top bits depend on every letter: WordMapMissFilter and
  // slot() read those.
  uint64_t hash() const { return lo * 0x9E3779B97F4A7C15ULL + hi * 0xC2B2AE3D27D4EB4FULL; }

  // The home slot of `hash` in an open-addressing table of `mask` + 1 slots,
  // a power of two: hash's top log2(mask + 1) bits. The shift is split in two
  // so that a one-slot table (mask 0) shifts by 63 and 1, not by 64.
  static uint64_t slot(uint64_t hash, uint64_t mask) {
    return ((hash >> 1) >> (63 - std::popcount(mask))) & mask;
  }

 private:
  const uint64_t& half(int letter) const { return letter < 16 ? lo : hi; }
  uint64_t& half(int letter) { return letter < 16 ? lo : hi; }
  static int shift(int letter) { return 4 * (letter < 16 ? letter : letter - 16); }
};

// MAGPIE's WordMap miss filter: a blocked Bloom filter over
// BitRack::hash(), ~16 bits per key, each key setting two bits of one
// 64-bit word, so a query is one load. Most lookups ask for a multiset that
// isn't there (~80% of HastyBot's), and the filter turns nearly all of them
// away without probing the slot table.
class WordMapMissFilter {
 public:
  WordMapMissFilter() = default;
  explicit WordMapMissFilter(size_t num_keys);

  void add(uint64_t hash) { words_[hash >> shift_] |= word_bits(hash); }
  bool may_contain(uint64_t hash) const;

 private:
  // The two bits a key sets in its word, from the hash bits just below the
  // word index.
  uint64_t word_bits(uint64_t hash) const;

  std::vector<uint64_t> words_;  // power-of-two count
  int shift_ = 0;                // 64 - log2(words_.size()): top bits pick the word
};

class WordMap {
 public:
  static WordMap build(const Dictionary& dict);

  // The words of `length` whose letter multiset equals `key`, as a contiguous
  // block: word i at begin[i*length .. i*length+length). `begin` is null when
  // there are none.
  struct WordList {
    const Tile* begin = nullptr;
    int count = 0;
  };
  WordList lookup(int length, const BitRack& key) const;

  static constexpr int kMaxLen = 15;

  // Linear-probing slot; count == 0 marks it empty.
  struct Slot {
    BitRack key;
    uint32_t word_start = 0;
    uint32_t count = 0;
  };
  struct PerLength {
    std::vector<Tile> words;   // flat; word i occupies [i*len, (i+1)*len)
    std::vector<Slot> slots;   // open-addressing table, power-of-two size
    uint64_t mask = 0;         // slots.size() - 1
    WordMapMissFilter filter;  // checked before the slots
  };
  // The tables themselves, for a copy onto another device (gpu/).
  const PerLength& per_length(int length) const { return by_len_[length]; }

 private:
  std::array<PerLength, kMaxLen + 1> by_len_;  // indexed by word length (2..15)
};

}  // namespace scribblez

#include "inlines/lexicon/word_map.inl"
