document.addEventListener("DOMContentLoaded", () => {
  document.querySelector("#mode").onclick = () => {
    const root = document.documentElement;
    root.dataset.mode = root.dataset.mode === "dark" ? "light" : "dark";
    localStorage.setItem("sf-mode",root.dataset.mode);
  };
  document.querySelectorAll(".highlight-bibtex pre, .highlight-python pre, .highlight-pycon pre, .highlight-bash pre").forEach(pre => {
    const button = document.createElement("button");
    button.className = "copy";
    button.textContent = "Copy";
    button.onclick = async () => {
      const code = pre.textContent.replace(/^(>>> |\.\.\. )/gm,"");
      try {
        await navigator.clipboard.writeText(code);
        button.textContent = "Copied";
      } catch {
        const range = document.createRange();
        range.selectNodeContents(pre);
        window.getSelection().removeAllRanges();
        window.getSelection().addRange(range);
        button.textContent = "Selected";
      }
      setTimeout(() => button.textContent = "Copy",1400);
    };
    pre.parentNode.append(button);
  });
});
