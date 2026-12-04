import { useEffect, useState } from 'react';
import OppRackBelief from './OppRackBelief';
import { getJSON } from '../lib/api';
import { RackBeliefChart } from '../lib/surveyTypes';

// The opponent panel of the value network's Positions tab: the mover's belief
// about the opponent's rack at one known position under the rack inference model that
// played the generation the tab shows (/api/value_net/belief): a
// deep_bot tag's release of that number, a value_net tag's pinned
// model at every generation. The first request under a model charts every
// known position on the controller, about a second.

export default function ValueNetOppBelief({
  task, tag, position, generation,
}: {
  task: string;
  tag: string;
  position: number;
  generation: number;
}) {
  const [chart, setChart] = useState<RackBeliefChart | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setChart(null);
    setError(null);
    getJSON(`/api/value_net/belief?task=${task}&tag=${tag}&position=${position}&generation=${generation}`)
      .then((d: { belief: RackBeliefChart }) => { if (!cancelled) setChart(d.belief); })
      .catch((e: Error) => { if (!cancelled) setError(e.message); });
    return () => { cancelled = true; };
  }, [task, tag, position, generation]);
  if (error) return <div className="dbp-error">Opponent&apos;s rack: {error}</div>;
  if (!chart) {
    return (
      <div className="muted">
        <span className="scz-spinner" style={{ verticalAlign: 'middle' }} /> charting the opponent&apos;s rack…
      </div>
    );
  }
  return <OppRackBelief chart={chart} />;
}
