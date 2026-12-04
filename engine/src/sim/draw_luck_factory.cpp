// make_draw_luck (sim/win_table_draw_luck.h): the one place a game's luck
// rater reaches TensorRT, in scribblez_neural_agents beside the agents'
// factories.

#include "lexicon/hasty_equity.h"
#include "lexicon/lexicon.h"
#include "sim/served_draw_net.h"
#include "sim/win_table_draw_luck.h"

namespace scribblez {

std::unique_ptr<DrawLuckRater> make_draw_luck(int samples, const std::string& model) {
  HastyEquity::ensure_initialized(Lexicon::instance().name());
  if (model.empty()) return std::make_unique<WinTableDrawLuck>(samples);
  const LeaveValues& values = HastyEquity::instance().leave_values();
  return std::make_unique<WinTableDrawLuck>(
    samples, ServedDrawNet::shared(model, values.content_hash()), &Lexicon::instance().dict());
}

}  // namespace scribblez
