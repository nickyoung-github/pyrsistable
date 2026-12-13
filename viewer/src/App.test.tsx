import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { App } from "./App";
import { ExplorerProvider } from "./context";
import { FakeExplorer } from "./test-fakes";

function open(hash = "") {
  window.location.hash = hash;
  const explorer = new FakeExplorer();
  const queries = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={queries}>
      <ExplorerProvider value={explorer}>
        <App />
      </ExplorerProvider>
    </QueryClientProvider>,
  );
  return explorer;
}

const cells = () =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => within(row).getAllByRole("gridcell").map((cell) => cell.textContent));

afterEach(() => {
  window.location.hash = "";
});

test("choosing a type shows its objects, each as a row", async () => {
  open();
  expect(screen.getByText("Choose a type to see its objects.")).toBeTruthy();
  fireEvent.click(await screen.findByRole("button", { name: /Customer/ }));
  await screen.findByText("Ann");
  expect(cells()).toEqual([
    ["Ann", "Address/london", "9.5", "vip", "true"],
    ["Bob", "Address/paris", "11", "", "false"],
  ]);
  expect(screen.getByText("2 of 2 objects")).toBeTruthy();
  expect(window.location.hash).toBe("#/Customer");
  // The types can be searched
  fireEvent.change(screen.getByLabelText("Search types"), { target: { value: "cal" } });
  expect(within(screen.getByRole("navigation", { name: "Types" })).getAllByRole("button").length).toBe(1);
});

test("sorting and filtering are asked of the explorer", async () => {
  const explorer = open("#/Customer");
  await screen.findByText("Ann");
  fireEvent.click(screen.getByRole("columnheader", { name: "balance" }));
  await waitFor(() =>
    expect(explorer.queries.at(-1)).toMatchObject({ sort: [{ path: ["balance"], descending: false }], offset: 0 }),
  );
  fireEvent.click(await screen.findByRole("columnheader", { name: /balance/ }));
  await waitFor(() => expect(cells()[0][0]).toBe("Bob"));

  fireEvent.change(screen.getByLabelText("Value"), { target: { value: "an" } });
  fireEvent.click(screen.getByRole("button", { name: "Add filter" }));
  await waitFor(() =>
    expect(explorer.queries.at(-1)?.filters).toEqual([{ path: ["name"], op: "contains", value: "an" }]),
  );
  fireEvent.click(screen.getByRole("button", { name: "Remove filter" }));
  await waitFor(() => expect(explorer.queries.at(-1)?.filters).toEqual([]));
});

test("a filter may be one of several values, and true or false is chosen", async () => {
  const explorer = open("#/Customer");
  await screen.findByText("Ann");
  const add = () => fireEvent.click(screen.getByRole("button", { name: "Add filter" }));
  const choose = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });

  choose("Comparison", "one_of");
  choose("Value", "Ann, Bob");
  add();
  const names = { path: ["name"], op: "one_of", value: ["Ann", "Bob"] };
  await waitFor(() => expect(explorer.queries.at(-1)?.filters).toEqual([names]));
  expect(screen.getByText(/name is one of Ann, Bob/)).toBeTruthy();

  // True, until false is chosen: not whatever was typed for another column
  choose("Column", "active");
  choose("Comparison", "equals");
  expect(screen.getByLabelText("Value").tagName).toBe("SELECT");
  add();
  choose("Value", "false");
  add();
  await waitFor(() =>
    expect(explorer.queries.at(-1)?.filters).toEqual([
      names,
      { path: ["active"], op: "equals", value: true },
      { path: ["active"], op: "equals", value: false },
    ]),
  );
});

test("a column of numbers or of true and false is not offered contains", async () => {
  const explorer = open("#/Customer");
  await screen.findByText("Ann");
  const comparison = () => screen.getByLabelText("Comparison") as HTMLSelectElement;
  const offered = () => [...comparison().options].map((option) => option.value);
  expect(comparison().value).toBe("contains");

  // Which would find nothing: "=" stands in for it
  fireEvent.change(screen.getByLabelText("Column"), { target: { value: "active" } });
  expect(offered()).not.toContain("contains");
  expect(comparison().value).toBe("equals");
  fireEvent.click(screen.getByRole("button", { name: "Add filter" }));
  await waitFor(() =>
    expect(explorer.queries.at(-1)?.filters).toEqual([{ path: ["active"], op: "equals", value: true }]),
  );

  // And is offered again for a column of text
  fireEvent.change(screen.getByLabelText("Column"), { target: { value: "name" } });
  expect(offered()).toContain("contains");
  expect(comparison().value).toBe("contains");
});

test("a click on a row shows the object beside the table", async () => {
  open("#/Customer");
  fireEvent.click(await screen.findByText("Ann"));
  const panel = await screen.findByRole("complementary", { name: "Object" });
  await within(panel).findByText("Written", { exact: false });
  expect(within(panel).getByText("9.5")).toBeTruthy();
  expect(within(panel).getByText(/by hades on styx/)).toBeTruthy();
  // A list is opened up
  expect(within(panel).getByText("0")).toBeTruthy();
  fireEvent.click(within(panel).getByRole("button", { name: "Close" }));
  await waitFor(() => expect(screen.queryByRole("complementary", { name: "Object" })).toBeNull());
});

test("a right-click on a row offers its history, which marks what each version changed", async () => {
  open("#/Customer");
  fireEvent.contextMenu(await screen.findByText("Ann"), { clientX: 10, clientY: 20 });
  const menu = screen.getByRole("menu");
  expect(within(menu).getAllByRole("menuitem").map((item) => item.textContent)).toEqual([
    "Show values",
    "Show history",
    "Copy object id",
  ]);
  fireEvent.click(within(menu).getByText("Show history"));
  expect(screen.queryByRole("menu")).toBeNull();
  expect(window.location.hash).toBe("#/Customer?object=Customer%2Fann&panel=history");

  const versions = await screen.findByRole("list", { name: "Versions" });
  expect(within(versions).getAllByRole("button").map((button) => button.textContent)).toEqual([
    expect.stringContaining("hadesChanged balance"),
    expect.stringContaining("charonFirst version"),
  ]);
  const panel = screen.getByRole("complementary", { name: "Object" });
  expect(within(panel).getByText("9.5").closest(".tree-node")?.className).toContain("changed");
  // The older version shows the value as it was
  fireEvent.click(within(versions).getAllByRole("button")[1]);
  expect(within(panel).getByText("1").closest(".tree-node")?.className).not.toContain("changed");
});

test("a double-click on a reference goes to the object it refers to", async () => {
  open("#/Customer");
  fireEvent.doubleClick(await screen.findByText("Address/paris"));
  await waitFor(() => expect(window.location.hash).toBe("#/Address?object=Address%2Fparis"));
  await screen.findByText("2 of 2 objects");
  expect(screen.getByRole("region", { name: "Address" })).toBeTruthy();
  expect(screen.getByRole("row", { selected: true }).textContent).toBe("Paris");
  // A double-click elsewhere shows the row's own object
  fireEvent.doubleClick(within(screen.getByRole("grid")).getByText("London"));
  await waitFor(() => expect(window.location.hash).toBe("#/Address?object=Address%2Flondon"));
});

test("a reference is offered in the menu, and can be opened up in place or followed from the panel", async () => {
  open("#/Customer?object=Customer%2Fann");
  const panel = await screen.findByRole("complementary", { name: "Object" });
  fireEvent.click(await within(panel).findByRole("button", { name: "Open address" }));
  expect(await within(panel).findByText("London")).toBeTruthy();
  fireEvent.click(within(panel).getByRole("button", { name: "Go to address" }));
  await waitFor(() => expect(window.location.hash).toBe("#/Address?object=Address%2Flondon"));

  window.location.hash = "#/Customer";
  fireEvent.contextMenu(await screen.findByText("Address/paris"));
  fireEvent.click(screen.getByRole("menuitem", { name: "Go to Address/paris" }));
  await waitFor(() => expect(window.location.hash).toBe("#/Address?object=Address%2Fparis"));
});

test("a timelined object shows its state and the events it comes from", async () => {
  open("#/Calendar");
  fireEvent.contextMenu(await screen.findByText("XLON"));
  fireEvent.click(screen.getByRole("menuitem", { name: "Show CalendarState events" }));
  const events = await screen.findByRole("table", { name: "Events" });
  const rows = within(events).getAllByRole("row").slice(1);
  expect(rows.map((row) => within(row).getAllByRole("cell").map((cell) => cell.textContent)[1])).toEqual([
    "created",
    "removednot counted",
  ]);
  expect(within(rows[1]).getByText("holidays › 2022-12-25")).toBeTruthy();
  // Escape closes a menu without choosing from it
  fireEvent.contextMenu(screen.getByText("XLON"));
  fireEvent.keyDown(window, { key: "Escape" });
  expect(screen.queryByRole("menu")).toBeNull();
});

test("the times to read as of are kept in the address", async () => {
  open("#/Customer");
  await screen.findByText("Ann");
  fireEvent.change(screen.getByLabelText("Known as of"), { target: { value: "2026-12-01T10:00:00" } });
  await waitFor(() => expect(window.location.hash).toContain("entry=2026-12-01T"));
  fireEvent.click(await screen.findByRole("button", { name: "Latest" }));
  await waitFor(() => expect(window.location.hash).toBe("#/Customer"));
});
