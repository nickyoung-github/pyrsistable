// The panel beside the table that shows one object: its values, the history of its versions, or the events of
// one of its timelines.
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { typeOf, type AsOf, type Change, type TimelineEvent, type TypeSchema, type Values, type Version } from "../api/explorer";
import { useExplorer } from "../context";
import { formatTime, formatValue, shortId } from "../format";
import { ObjectTree, ValueTree } from "./ValueTree";

interface PanelProps {
  objectId: string;
  schema: TypeSchema;
  asOf: AsOf;
  onOpen(objectId: string): void;
}

function Written({ version }: { version: Version }) {
  return (
    <div className="written">
      {version.deleted && <span className="badge deleted">deleted</span>}
      Written {formatTime(version.entry_time)} by {version.user} on {version.host}
      {version.effective_time !== version.entry_time && <>, effective {formatTime(version.effective_time)}</>}
    </div>
  );
}

function ValuesPanel({ objectId, schema, asOf, onOpen }: PanelProps) {
  const explorer = useExplorer();
  const object = useQuery({ queryKey: ["read", objectId, asOf], queryFn: () => explorer.read(objectId, asOf) });
  if (object.error) return <div className="note error">{object.error.message}</div>;
  if (!object.data) return <div className="note">Loading…</div>;
  return (
    <>
      <Written version={object.data.version} />
      <ObjectTree values={object.data.values as Values} columns={schema.columns} asOf={asOf} onOpen={onOpen} />
    </>
  );
}

const describe = (change: Change, first: boolean) =>
  change.version.deleted ? "Deleted" : first ? "First version" : `Changed ${change.changed.join(", ") || "nothing"}`;

function HistoryPanel({ objectId, schema, asOf, onOpen }: PanelProps) {
  const explorer = useExplorer();
  const history = useQuery({ queryKey: ["history", objectId], queryFn: () => explorer.history(objectId) });
  const [chosen, setChosen] = useState(0);
  if (history.error) return <div className="note error">{history.error.message}</div>;
  if (!history.data) return <div className="note">Loading…</div>;
  const versions = history.data;
  const shown = versions[Math.min(chosen, versions.length - 1)];
  // A Timelined object's states are worked out from events, so they are not part of its own versions
  const columns = schema.columns.filter((column) => !column.state);
  return (
    <>
      <ol className="versions" aria-label="Versions">
        {versions.map((change, index) => (
          <li key={change.version.entry_time}>
            <button className={change === shown ? "version chosen" : "version"} onClick={() => setChosen(index)}>
              <span className="version-time">{formatTime(change.version.entry_time)}</span>
              <span className="version-user">{change.version.user}</span>
              <span className="version-what">{describe(change, index === versions.length - 1)}</span>
            </button>
          </li>
        ))}
      </ol>
      <Written version={shown.version} />
      <ObjectTree values={shown.values as Values} columns={columns} changed={shown.changed} asOf={asOf} onOpen={onOpen} />
    </>
  );
}

function detail(event: TimelineEvent): string {
  if (event.kind === "removed") return event.paths.map((path) => path.join(" › ")).join(", ");
  if (event.kind === "deleted") return `deletes ${shortId(event.deletes ?? "")}`;
  return formatValue(event.state as Values | null);
}

function TimelinePanel({ objectId, schema, asOf, onOpen, of }: PanelProps & { of: string }) {
  const explorer = useExplorer();
  const timeline = useQuery({
    queryKey: ["timeline", objectId, of, asOf],
    queryFn: () => explorer.timeline(objectId, of, asOf),
  });
  if (timeline.error) return <div className="note error">{timeline.error.message}</div>;
  if (!timeline.data) return <div className="note">Loading…</div>;
  const type = schema.columns.find((column) => column.name === of)?.type;
  return (
    <>
      {timeline.data.cancelled && <div className="written"><span className="badge deleted">cancelled</span></div>}
      <ValueTree label={of} value={timeline.data.state as Values} type={type} asOf={asOf} onOpen={onOpen} />
      <table className="events" aria-label="Events">
        <thead>
          <tr>
            <th>#</th>
            <th>Event</th>
            <th>Effective</th>
            <th>By</th>
            <th>What</th>
          </tr>
        </thead>
        <tbody>
          {timeline.data.events.map((event) => (
            <tr key={event.object_id} className={event.active ? undefined : "inactive"}>
              <td>{event.number}</td>
              <td>
                {event.kind}
                {!event.active && <span className="badge">not counted</span>}
              </td>
              <td>{formatTime(event.version.effective_time)}</td>
              <td>{event.version.user}</td>
              <td className="event-detail">{detail(event)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

interface InspectorProps {
  objectId: string;
  /** "history", "timeline:<state>", or null for the object's values */
  panel: string | null;
  asOf: AsOf;
  onPanel(panel: string | null): void;
  onOpen(objectId: string): void;
  onClose(): void;
}

export function Inspector({ objectId, panel, asOf, onPanel, onOpen, onClose }: InspectorProps) {
  const explorer = useExplorer();
  const typeName = typeOf(objectId);
  const schema = useQuery({ queryKey: ["schema", typeName], queryFn: () => explorer.schema(typeName) });
  const tabs: [string | null, string][] = [
    [null, "Values"],
    ["history", "History"],
    ...(schema.data?.states ?? []).map((state): [string, string] => [`timeline:${state}`, `${state} events`]),
  ];
  const props = schema.data && { objectId, schema: schema.data, asOf, onOpen };
  return (
    <aside className="inspector" aria-label="Object">
      <header className="inspector-head">
        <span className="inspector-title" title={objectId}>
          {shortId(objectId)}
        </span>
        <button className="plain" aria-label="Close" onClick={onClose}>
          ✕
        </button>
      </header>
      <nav className="tabs">
        {tabs.map(([id, label]) => (
          <button key={label} className={id === panel ? "tab chosen" : "tab"} onClick={() => onPanel(id)}>
            {label}
          </button>
        ))}
      </nav>
      <div className="inspector-body">
        {schema.error && <div className="note error">{schema.error.message}</div>}
        {props && panel === null && <ValuesPanel {...props} />}
        {props && panel === "history" && <HistoryPanel {...props} />}
        {props && panel?.startsWith("timeline:") && <TimelinePanel {...props} of={panel.slice("timeline:".length)} />}
      </div>
    </aside>
  );
}
