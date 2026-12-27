// One saved end: its photo with the marked arrows, or the printed face.
export default function ({ parentElement, data }) {
  const root = parentElement.querySelector(".shot"), svg = root.querySelector("svg"), button = root.querySelector("button");
  const turn = root.__turn = {};
  let photo = data.photo, showPhoto = true;
  const [dx, dy, scale] = data.view;
  const draw = () => {
    const back = photo && showPhoto
      ? `<image href="${photo}" width="900" height="900" preserveAspectRatio="none" transform="translate(${450 + dx} ${450 + dy}) scale(${scale}) translate(-450 -450)"/>`
      : data.rings;
    svg.innerHTML = back + data.points.map(([x, y], i) =>
      `<circle cx="${x}" cy="${y}" r="13" fill="none" stroke="#fff" stroke-width="7"/><circle cx="${x}" cy="${y}" r="13" fill="none" stroke="#111827" stroke-width="3.5"/>`
      + `<circle cx="${x}" cy="${y}" r="2.6" fill="#111827" stroke="#fff"/>`
      + `<circle cx="${x + 21}" cy="${y - 18}" r="12" fill="#111827" stroke="#fff" stroke-width="1.6"/>`
      + `<text x="${x + 21}" y="${y - 12.4}" text-anchor="middle" font-size="16" font-weight="700" font-family="sans-serif" fill="#fff">${i + 1}</text>`).join("");
    button.hidden = !photo;
    button.textContent = showPhoto ? data.labels.face : data.labels.photo;
  };
  svg.setAttribute("aria-label", data.labels.aria);
  button.onclick = () => { showPhoto = !showPhoto; draw(); };
  draw();
  readOne("photos", data.id).then(async (bytes) => {
    if (!bytes || root.__turn !== turn) return;
    photo = await toDataUrl(jpeg(bytes));
    if (root.__turn === turn) draw();
  }).catch(() => {});
}
