// The score card as drawn by the app. The picture is made in the browser,
// because only the device has fonts for every language.
export default function ({ parentElement, data }) {
  const root = parentElement.querySelector(".card");
  const sheet = root.querySelector(".sheet"), button = root.querySelector("button"), note = root.querySelector(".note");
  if (root.__svg === data.svg && button.textContent === data.labels.save) return;
  root.__svg = data.svg;
  sheet.innerHTML = data.svg; // built by the app with every text escaped
  button.textContent = data.labels.save;
  button.hidden = !data.labels.save;
  note.textContent = "";
  if (button.hidden) return; // the short board is only looked at
  // Ready before the tap: phones only open the share sheet right after one.
  const picture = new Promise((done, fail) => {
    const image = new Image();
    image.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth * 2;
      canvas.height = image.naturalHeight * 2;
      canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => blob ? done(new File([blob], `${data.name}.png`, { type: "image/png" })) : fail(new Error("empty")), "image/png");
    };
    image.onerror = () => fail(new Error("svg"));
    image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(data.svg);
  });
  picture.catch(() => {});
  button.onclick = async () => {
    try {
      const file = await picture;
      const touch = matchMedia("(pointer: coarse)").matches;
      if (touch && navigator.canShare?.({ files: [file] })) {
        try { await navigator.share({ files: [file] }); return; }
        catch (error) { if (error.name === "AbortError") return; } // else save it
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(file);
      link.download = file.name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    } catch { note.textContent = data.labels.failed; }
  };
}
