// A line over the last ten minutes, with a crosshair. One measure per chart.

import { useRef, useState } from "react";

const WIDTH = 600;
const HEIGHT = 120;

export function TimeChart(props: {
  title: string;
  points: { time: number; value: number | null }[];
  max: number;
  format: (value: number) => string;
  span?: number;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [pointed, setPointed] = useState<number | null>(null);
  const span = props.span ?? 600;
  const end = props.points.at(-1)?.time ?? 0;
  const x = (time: number) => WIDTH - ((end - time) / span) * WIDTH;
  const y = (value: number) => HEIGHT - (Math.min(value, props.max) / props.max) * HEIGHT;
  const usable = props.points.filter((p): p is { time: number; value: number } => p.value !== null && end - p.time <= span);
  const latest = usable.at(-1);
  const focus = pointed === null ? null : usable.reduce<(typeof usable)[number] | null>(
    (best, p) => (best === null || Math.abs(x(p.time) - pointed) < Math.abs(x(best.time) - pointed) ? p : best),
    null,
  );
  const line = path(usable.map((p) => [x(p.time), y(p.value)]), usable);
  const shown = focus ?? latest;

  return (
    <figure className="chart">
      <figcaption>
        <span className="chart-title">{props.title}</span>
        <span className="chart-value">
          {shown ? props.format(shown.value) : "not available"}
          {focus && <span className="chart-ago">{ago(end - focus.time)}</span>}
        </span>
      </figcaption>
      <svg
        ref={svg}
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={`${props.title}, last ten minutes. Now ${latest ? props.format(latest.value) : "not available"}.`}
        onMouseMove={(event) => {
          const box = svg.current!.getBoundingClientRect();
          setPointed(((event.clientX - box.left) / box.width) * WIDTH);
        }}
        onMouseLeave={() => setPointed(null)}
      >
        {[0.5, 1].map((share) => (
          <line key={share} className="chart-grid" x1="0" x2={WIDTH} y1={HEIGHT * (1 - share) + 0.5} y2={HEIGHT * (1 - share) + 0.5} />
        ))}
        {usable.length > 1 && (
          <>
            <path className="chart-area" d={`${line} L${x(usable.at(-1)!.time)},${HEIGHT} L${x(usable[0]!.time)},${HEIGHT} Z`} />
            <path className="chart-line" d={line} />
          </>
        )}
        {focus && <line className="chart-cross" x1={x(focus.time)} x2={x(focus.time)} y1="0" y2={HEIGHT} />}
      </svg>
      <div className="chart-scale" aria-hidden="true">
        <span>10 min ago</span>
        <span>scale 0 to {props.format(props.max)}</span>
        <span>now</span>
      </div>
    </figure>
  );
}

/** Join points with a line, and leave a gap where samples are missing. */
function path(points: [number, number][], times: { time: number }[]): string {
  return points
    .map(([px, py], i) => {
      const gap = i > 0 && times[i]!.time - times[i - 1]!.time > 5;
      return `${i === 0 || gap ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
    })
    .join(" ");
}

function ago(seconds: number): string {
  return seconds < 60 ? `${Math.round(seconds)} s ago` : `${Math.round(seconds / 60)} min ago`;
}
