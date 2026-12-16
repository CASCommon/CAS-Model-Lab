import { parameters, variantLabel } from "../lib/format";
import type { Model } from "../lib/types";

/** The models of the library with a check box each. Chosen ones keep the order in which they were chosen. */
export function ModelChoices(props: {
  models: Model[];
  chosen: string[];
  onChange: (chosen: string[]) => void;
  most?: number;
}) {
  const { models, chosen, onChange } = props;
  if (models.length === 0) {
    return (
      <p>
        The library is empty. <a href="#/models/add">Add a model</a> first.
      </p>
    );
  }
  const full = chosen.length >= (props.most ?? Infinity);
  return (
    <ul className="choices">
      {models.map((model) => (
        <li key={model.id}>
          <label className="check">
            <input
              type="checkbox"
              checked={chosen.includes(model.id)}
              disabled={full && !chosen.includes(model.id)}
              onChange={(e) => onChange(e.target.checked ? [...chosen, model.id] : chosen.filter((id) => id !== model.id))}
            />
            <span>
              <strong>{model.name}</strong>
              <span>
                {[variantLabel[model.variant], model.param_count && parameters(model.param_count), model.quantization]
                  .filter(Boolean)
                  .join(", ")}
              </span>
            </span>
          </label>
          <span>{model.fit?.headline ?? "Runs on a server"}</span>
        </li>
      ))}
    </ul>
  );
}
