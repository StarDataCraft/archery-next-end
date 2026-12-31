// Scores by hand: tap a value and it goes to the marked box.
export default function ({ parentElement, data, setStateValue }) {
  const root = parentElement.querySelector(".pad");
  const fresh = root.__rev !== data.rev;
  if (fresh) Object.assign(root, { __rev: data.rev, __labels: data.labels.slice(0, data.slots) });
  root.__labels.length = Math.min(root.__labels.length, data.slots);
  if (fresh || root.__at === undefined || root.__at >= data.slots) root.__at = Math.min(root.__labels.length, data.slots - 1);
  const fill = { X: 10, M: 0 };
  const colour = (label) => data.fill[label in fill ? fill[label] : label] ?? "#EEF2F4";
  const ink = (label) => ["3", "4", "5", "6", "7", "8"].includes(label) ? "#fff" : "#16242D";
  const box = (label, className, text, aria, act) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    button.textContent = text;
    button.setAttribute("aria-label", aria);
    if (label) { button.style.background = colour(label); button.style.color = ink(label); }
    button.addEventListener("click", act);
    return button;
  };
  const send = () => { draw(); setStateValue("value", { rev: data.rev, labels: root.__labels.slice() }); };
  function draw() {
    const boxes = document.createElement("div"), keys = document.createElement("div");
    boxes.className = "boxes";
    keys.className = data.values.length > 11 ? "keys wide" : "keys";
    for (let i = 0; i < data.slots; i++) {
      const label = root.__labels[i];
      const one = box(label, i === root.__at ? "at" : "", label ?? "", `${data.text.arrow} ${i + 1}: ${label ?? "–"}`,
        () => { if (i <= root.__labels.length) { root.__at = i; draw(); } });
      if (i === root.__at) one.setAttribute("aria-current", "true");
      boxes.append(one);
    }
    for (const value of data.values) keys.append(box(value, "", value, value, () => {
      root.__labels[root.__at] = value;
      root.__at = Math.min(root.__at + 1, data.slots - 1);
      send();
    }));
    const back = box(null, "back", "⌫", data.text.back, () => {
      if (data.fixed || !root.__labels.length) return;
      root.__labels.pop();
      root.__at = root.__labels.length;
      send();
    });
    back.hidden = data.fixed;
    keys.append(back);
    root.replaceChildren(boxes, keys);
  }
  draw();
}
