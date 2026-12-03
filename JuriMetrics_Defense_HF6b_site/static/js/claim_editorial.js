(() => {
    const form = document.querySelector(".claim-form");
    if (!form) return;

    const input = form.querySelector("#claim-pdf");
    const drop = form.querySelector(".claim-drop");
    const name = form.querySelector("#claim-file-name");
    const button = form.querySelector("button[type='submit']");
    const status = form.querySelector(".claim-form-status");

    const syncFile = () => {
        const file = input.files[0];
        name.textContent = file ? file.name : "Файл не вибрано";
        drop.toggleAttribute("data-selected", Boolean(file));
    };
    input.addEventListener("change", syncFile);
    form.addEventListener("submit", () => {
        button.disabled = true;
        status.textContent = "Аналізуємо PDF…";
    });
    window.addEventListener("pageshow", () => {
        button.disabled = false;
        status.textContent = "";
        syncFile();
    });
})();
