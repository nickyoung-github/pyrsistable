// An Explorer for tests, which answers from a few objects held here
import type { Explorer, Change, Column, Page, Query, Row, StoredObject, Timeline, TypeSchema, ValueType, Version } from "./api/explorer";

const type = (kind: ValueType["kind"], more: Partial<ValueType> = {}): ValueType => ({
  kind,
  optional: false,
  refers_to: [],
  fields: [],
  items: null,
  keys: null,
  ...more,
});
const column = (name: string, valueType: ValueType, more: Partial<Column> = {}): Column => ({
  name,
  type: valueType,
  identifies: false,
  state: false,
  queryable: true,
  ...more,
});

export const VERSION: Version = {
  entry_time: "2026-12-09T12:00:00Z",
  effective_time: "2026-12-09T12:00:00Z",
  user: "hades",
  host: "styx",
  deleted: false,
};
const holidays = type("map", { keys: type("date"), items: type("text") });
export const SCHEMAS: Record<string, TypeSchema> = {
  Customer: {
    name: "Customer",
    states: [],
    columns: [
      column("name", type("text"), { identifies: true }),
      column("address", type("reference", { refers_to: ["Address"] })),
      column("balance", type("decimal")),
      column("tags", type("list", { items: type("text") })),
      column("active", type("boolean")),
    ],
  },
  Address: { name: "Address", states: [], columns: [column("city", type("text"), { identifies: true })] },
  Calendar: {
    name: "Calendar",
    states: ["CalendarState"],
    columns: [
      column("name", type("text"), { identifies: true }),
      column("CalendarState", type("struct", { fields: [column("holidays", holidays)] }), { state: true }),
    ],
  },
};
export const ROWS: Record<string, Row[]> = {
  Customer: [
    { object_id: "Customer/ann", version: VERSION, values: { name: "Ann", address: "Address/london", balance: "9.50", tags: ["vip"], active: true } },
    { object_id: "Customer/bob", version: VERSION, values: { name: "Bob", address: "Address/paris", balance: "11.00", tags: [], active: false } },
  ],
  Address: [
    { object_id: "Address/london", version: VERSION, values: { city: "London" } },
    { object_id: "Address/paris", version: VERSION, values: { city: "Paris" } },
  ],
  Calendar: [
    { object_id: "Calendar/xlon", version: VERSION, values: { name: "XLON", CalendarState: { holidays: { "2022-12-26": "Boxing Day" } } } },
  ],
};

/** Answers from SCHEMAS and ROWS, and keeps each query it was asked, for tests to look at */
export class FakeExplorer implements Explorer {
  queries: Query[] = [];

  private found(objectId: string): Row {
    const row = Object.values(ROWS).flat().find((r) => r.object_id === objectId);
    if (!row) throw new Error(`There is no object ${objectId}`);
    return row;
  }

  async types() {
    return Object.values(SCHEMAS).map(({ name, states }) => ({ name, states }));
  }

  async schema(typeName: string) {
    return SCHEMAS[typeName];
  }

  async objects(typeName: string, query: Query = {}): Promise<Page> {
    this.queries.push(query);
    const [sort] = query.sort ?? [];
    const rows = [...ROWS[typeName]];
    if (sort?.descending) rows.reverse();
    const { offset = 0, limit = 100 } = query;
    return { rows: rows.slice(offset, offset + limit), total: rows.length, as_of: { effective_time: null, entry_time: VERSION.entry_time } };
  }

  async read(objectId: string): Promise<StoredObject> {
    const row = this.found(objectId);
    const typeName = objectId.split("/")[0];
    return { ...row, type_name: typeName, timelines: SCHEMAS[typeName].states };
  }

  async history(objectId: string): Promise<Change[]> {
    const row = this.found(objectId);
    return [
      { ...row, changed: ["balance"] },
      { ...row, version: { ...VERSION, entry_time: "2026-12-08T12:00:00Z", user: "charon" }, values: { ...row.values, balance: "1.00" }, changed: [] },
    ];
  }

  async timeline(objectId: string, of: string): Promise<Timeline> {
    const state = this.found(objectId).values[of];
    return {
      object_id: objectId,
      of,
      state,
      cancelled: false,
      events: [
        { object_id: "EventCreated/1", number: 1, kind: "created", version: VERSION, active: true, state, paths: [], deletes: null },
        { object_id: "EventRemoved/2", number: 2, kind: "removed", version: VERSION, active: false, state: null, paths: [["holidays", "2022-12-25"]], deletes: null },
      ],
    };
  }
}
