
<script>
// Plotly Responsive Resize Handler
(function() {
    const resizePlotly = () => {
        const plotlyDivs = document.querySelectorAll('.plotly-graph-div');
        plotlyDivs.forEach(div => {
            if (div.data && div.layout) {
                Plotly.Plots.resize(div);
            }
        });
    };
    
    // Debounce resize events
    let resizeTimer;
    window.addEventListener('resize', () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(resizePlotly, 250);
    });
    
    // Initial resize after load
    window.addEventListener('load', () => {
        setTimeout(resizePlotly, 100);
    });
    
    // Resize when tabs change (if using tabbed interface)
    document.addEventListener('click', (e) => {
        if (e.target.classList.contains('tab-button')) {
            setTimeout(resizePlotly, 100);
        }
    });
})();
</script>
