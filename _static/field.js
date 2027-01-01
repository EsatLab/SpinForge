const slider = document.getElementById("field");
const config = {responsive:true, displayModeBar:false, scrollZoom:false};
const blue = "#0072b2", orange = "#d55e00", grid = "#dfe7ef";
function line(x, y, color, name, markers=false) {
  return {x, y, name, mode:markers?"markers":"lines", marker:{size:10,color},
    line:{color,width:3}, hovertemplate:name+"<br>%{x:.3f}, %{y:.3f}<extra></extra>"};
}
function guide(x, bottom, top) {
  return {type:"line", x0:x, x1:x, y0:bottom, y1:top,
          line:{dash:"dot",color:"#67788a",width:1.5},layer:"below"};
}
function layout(xTitle, yTitle, xr, yr, shapes) {
  const axis = {fixedrange:true,gridcolor:grid,zerolinecolor:"#acbac9",nticks:6};
  return {height:255, margin:{l:65,r:18,b:52,t:12},showlegend:false,
    font:{family:"Segoe UI, sans-serif",size:13,color:"#233953"}, shapes,
    xaxis:{...axis,range:xr,title:{text:xTitle,standoff:10}},
    yaxis:{...axis,range:yr,title:{text:yTitle,standoff:8}}};
}
function draw() {
  const B = Number(slider.value), i = data.fields.indexOf(B);
  const [lo,hi] = data.levels[i], gap = hi-lo, value = gap.toFixed(3);
  document.getElementById("reading").textContent = B.toFixed(2)+" T";
  Plotly.react("levels",[
    line(data.fields,data.levels.map(e=>e[0]),blue,"Lower level (T, meV)"),
    line(data.fields,data.levels.map(e=>e[1]),orange,"Upper level (T, meV)"),
    line([B],[lo],blue,"Lower level (T, meV)",true),
    line([B],[hi],orange,"Upper level (T, meV)",true)],
    layout("Magnetic field (T)","Energy (meV)",[0,8],[-0.52,0.52],[guide(B,lo,hi)]),config);
  Plotly.react("spectrum",[line(data.bias,data.spectra[i],blue,"Spectrum (mV, nS)")],
    layout("Sample bias (mV)","dI/dV (nS)",[-1.3,1.3],[9.6,14.4],
      gap ? [guide(-gap,9.6,14.4),guide(gap,9.6,14.4)] : []),config);
  document.getElementById("caption").textContent = B===0 ?
    "At zero field the two states have the same energy. An electron can flip the spin at any bias, so the spectrum is flat." :
    "At "+B+" T, the magnetic field splits the two spin states by "+value+" meV. "+
    "A tunneling electron can transfer this energy to the atom and flip its spin. "+
    "This inelastic process opens an additional tunneling channel, producing steps in the differential conductance. "+
    "The dotted lines mark the excitation thresholds at ±"+value+" mV."+
    (gap<0.18?" At this temperature the steps overlap. Increase the field to separate them.":" Increasing the field moves the two steps farther apart.");
}
slider.addEventListener("input",draw);
draw();
