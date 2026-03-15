document.addEventListener("DOMContentLoaded", function () {
    const form = document.querySelector(".search-form");
    const button = document.querySelector(".search-btn");
    const queryInput = document.querySelector("#query");

    // Disable button while submitting
    if (form && button) {
        form.addEventListener("submit", function () {
            button.disabled = true;
            button.textContent = "Searching...";
        });
    }

    // Click an example chip → fill query box and submit
    document.querySelectorAll(".example-list span").forEach(function (chip) {
        chip.style.cursor = "pointer";
        chip.addEventListener("click", function () {
            if (queryInput) {
                queryInput.value = chip.textContent.trim();
                queryInput.focus();
                if (form) form.submit();
            }
        });
    });
});