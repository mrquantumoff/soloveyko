import type { Fit, ModelEntry, ModelRole } from "../api";
import type { Models } from "../models";
import { Icon, formatBytes } from "../ui";

const FIT_LABEL: Record<Fit, string> = { recommended: "Recommended", good: "Good fit", slow: "Slow", "too-big": "Too big" };

const gb = (mb: number) => `${(mb / 1024).toFixed(mb < 10240 ? 1 : 0)} GB`;

interface Props {
  models: Models;
  onClose: () => void;
  confirm: (message: string, label?: string) => Promise<boolean>;
}

export function ModelsPanel({ models, onClose, confirm }: Props) {
  const { system } = models;
  const choose = async (role: ModelRole, model: ModelEntry | null) => {
    if (model?.fit === "too-big") {
      const ok = await confirm(`${model.name} probably won't fit on this machine. ${model.fitReason}. Use it anyway?`, "Use anyway");
      if (!ok) return;
    }
    models.setActive(role, model?.id ?? null);
  };

  return (
    <aside className="drawer" aria-label="Models">
      <header className="drawer-head">
        <h2>Models</h2>
        <button className="icon-btn" onClick={onClose} aria-label="Close models">
          <Icon name="close" />
        </button>
      </header>
      <div className="drawer-body">
        {system && (
          <section className="system">
            <div className="system-row">
              {system.gpus.map((g) => (
                <span key={g.name} className="stat">
                  <Icon name="chip" />
                  {g.name}
                  {g.vramMb !== null && <b>{gb(g.vramMb)}</b>}
                </span>
              ))}
              {system.gpus.length === 0 && <span className="stat">No GPU detected</span>}
              <span className="stat">
                RAM <b>{gb(system.ramMb)}</b>
              </span>
              <span className="stat">
                Backend <b>{system.gpuBackend}</b>
              </span>
            </div>
            <p className="muted">{system.recommendation}</p>
          </section>
        )}
        <ModelSection title="Aligners" role="aligner" models={models} choose={choose} />
        <ModelSection title="Vocal separators" role="separator" models={models} choose={choose} allowNone />
      </div>
    </aside>
  );
}

interface SectionProps {
  title: string;
  role: ModelRole;
  models: Models;
  choose: (role: ModelRole, model: ModelEntry | null) => void;
  allowNone?: boolean;
}

function ModelSection({ title, role, models, choose, allowNone }: SectionProps) {
  const list = models.models.filter((m) => m.role === role);
  const active = models.active[role];
  return (
    <section className="model-section">
      <h3>{title}</h3>
      {allowNone && (
        <label className={`model-card none ${active === null ? "active" : ""}`}>
          <input type="radio" name={role} checked={active === null} onChange={() => choose(role, null)} />
          <div className="model-main">
            <div className="model-title">None</div>
            <div className="muted">Align against the full mix. Fastest; less accurate on dense arrangements.</div>
          </div>
        </label>
      )}
      {list.map((m) => (
        <ModelCard key={m.id} model={m} models={models} active={active === m.id} onChoose={() => choose(role, m)} />
      ))}
    </section>
  );
}

function ModelCard({ model: m, models, active, onChoose }: { model: ModelEntry; models: Models; active: boolean; onChoose: () => void }) {
  const progress = models.progress[m.id];
  const pct = progress && progress.total > 0 ? (progress.downloaded / progress.total) * 100 : 0;
  return (
    <label className={`model-card ${active ? "active" : ""}`}>
      <input type="radio" name={m.role} checked={active} onChange={onChoose} />
      <div className="model-main">
        <div className="model-title">
          {m.name}
          <span className={`fit fit-${m.fit}`} title={m.fitReason}>
            {FIT_LABEL[m.fit]}
          </span>
          {m.installed && <span className="installed">Installed</span>}
        </div>
        <div className="muted">{m.description}</div>
        <dl className="model-specs">
          <div>
            <dt>Size</dt>
            <dd>{formatBytes(m.downloadBytes)}</dd>
          </div>
          <div>
            <dt>VRAM</dt>
            <dd>~{gb(m.vramMb)}</dd>
          </div>
          <div>
            <dt>RAM (CPU)</dt>
            <dd>~{gb(m.ramMb)}</dd>
          </div>
          <div>
            <dt>License</dt>
            <dd>{m.license}</dd>
          </div>
          <div>
            <dt>Languages</dt>
            <dd>{m.languages}</dd>
          </div>
        </dl>
        {progress && (
          <div className="progress" aria-label={`Downloading ${m.name}`}>
            <div className="progress-bar" style={{ width: `${pct}%` }} />
            <span>
              {formatBytes(progress.downloaded)} / {formatBytes(progress.total)}
            </span>
          </div>
        )}
      </div>
      <div className="model-actions">
        {progress ? (
          <button onClick={() => models.cancel(m.id)}>Cancel</button>
        ) : m.installed ? (
          <button className="ghost" onClick={() => void models.remove(m.id)} title="Delete from disk">
            <Icon name="trash" />
            Delete
          </button>
        ) : (
          <button className="primary" onClick={() => void models.download(m.id)}>
            <Icon name="download" />
            Download
          </button>
        )}
      </div>
    </label>
  );
}
