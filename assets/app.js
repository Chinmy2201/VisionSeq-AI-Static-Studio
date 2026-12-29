(function () {
  "use strict";

  const $ = (selector, scope = document) => scope.querySelector(selector);
  const $$ = (selector, scope = document) => Array.from(scope.querySelectorAll(selector));

  const Utils = {
    clamp(value, min, max) { return Math.max(min, Math.min(max, value)); },
    lerp(a, b, t) { return a + (b - a) * t; },
    normalize(values) {
      const low = Math.min(...values);
      const high = Math.max(...values);
      const range = high - low || 1;
      return values.map(value => (value - low) / range);
    },
    hexForValue(value) {
      const v = Math.round(value);
      if (v > 128) return `rgb(${this.clamp(160 + v - 128, 160, 255)}, ${this.clamp(220 - v / 3, 70, 220)}, 255)`;
      if (v < 0) return `rgb(70, ${this.clamp(90 + v, 45, 90)}, ${this.clamp(145 - v, 125, 145)})`;
      return `rgb(${70 + v / 2}, ${92 + v / 2}, ${115 + v / 3})`;
    },
    setRangeFill(input) {
      const min = Number(input.min || 0);
      const max = Number(input.max || 100);
      const percent = ((Number(input.value) - min) / (max - min)) * 100;
      input.style.background = `linear-gradient(90deg, var(--cyan) ${percent}%, #273147 ${percent}%)`;
    }
  };

  const Navigation = {
    init() {
      $$("[data-nav]").forEach(button => {
        button.addEventListener("click", () => this.open(button.dataset.nav));
      });
      $("#menu-button").addEventListener("click", () => {
        const sidebar = $("#sidebar");
        const open = sidebar.classList.toggle("open");
        $("#menu-button").setAttribute("aria-expanded", String(open));
      });
      window.addEventListener("resize", () => {
        if (window.innerWidth > 820) {
          $("#sidebar").classList.remove("open");
          $("#menu-button").setAttribute("aria-expanded", "false");
        }
      });
    },
    open(name) {
      $$(".view").forEach(view => view.classList.remove("active"));
      const target = $(`#view-${name}`);
      if (target) target.classList.add("active");
      $$(".nav-item").forEach(item => item.classList.toggle("active", item.dataset.nav === name));
      $("#sidebar").classList.remove("open");
      $("#menu-button").setAttribute("aria-expanded", "false");
      window.scrollTo({ top: 0, behavior: "smooth" });
      if (name === "sequence") window.dispatchEvent(new Event("resize"));
    }
  };

  const Overview = {
    init() {
      this.drawGrid("#overview-cnn-grid", 36, 10);
      this.drawGrid("#overview-output-grid", 36, 90);
    },
    drawGrid(selector, count, seed) {
      const grid = $(selector);
      if (!grid) return;
      grid.innerHTML = "";
      for (let i = 0; i < count; i++) {
        const cell = document.createElement("span");
        const edge = i % 6 >= 3;
        const value = Utils.clamp(seed + (edge ? (i * 7) % 45 : (i * 3) % 22), 20, 230);
        cell.style.background = `rgb(${value / 3}, ${70 + value / 5}, ${100 + value / 3})`;
        grid.appendChild(cell);
      }
    }
  };

  const CNNModule = {
    size: 8,
    activeKernel: null,
    animationFrame: null,
    filters: {
      vertical: [[-1,0,1],[-2,0,2],[-1,0,1]],
      horizontal: [[-1,-2,-1],[0,0,0],[1,2,1]],
      laplacian: [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]],
      sharpen: [[0,-1,0],[-1,5,-1],[0,-1,0]],
      blur: [[.0625,.125,.0625],[.125,.25,.125],[.0625,.125,.0625]],
      custom: [[-1,0,1],[-2,0,2],[-1,0,1]]
    },
    init() {
      this.buildKernel();
      $("#input-pattern").addEventListener("change", () => this.apply());
      $("#filter-preset").addEventListener("change", () => {
        const preset = $("#filter-preset").value;
        if (preset !== "custom") this.loadPreset(preset);
        this.apply();
      });
      $("#reset-kernel").addEventListener("click", () => this.loadPreset("vertical"));
      $("#apply-filter").addEventListener("click", () => this.apply(true));
      $("#animate-filter").addEventListener("click", () => this.animate());
      this.loadPreset("vertical");
    },
    buildKernel() {
      const grid = $("#kernel-grid");
      grid.innerHTML = "";
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          const input = document.createElement("input");
          input.type = "number";
          input.step = "0.25";
          input.value = "0";
          input.setAttribute("aria-label", `Kernel row ${r + 1} column ${c + 1}`);
          input.dataset.row = r;
          input.dataset.col = c;
          input.addEventListener("change", () => {
            $("#filter-preset").value = "custom";
            this.apply();
          });
          grid.appendChild(input);
        }
      }
    },
    loadPreset(name) {
      const preset = this.filters[name];
      $$("#kernel-grid input").forEach(input => {
        input.value = preset[Number(input.dataset.row)][Number(input.dataset.col)];
      });
      $("#filter-preset").value = name;
      this.apply();
    },
    makeInput(name) {
      const grid = Array.from({length:this.size}, () => Array(this.size).fill(30));
      for (let r = 0; r < this.size; r++) {
        for (let c = 0; c < this.size; c++) {
          if (name === "edge") grid[r][c] = c < 4 ? 45 : 210;
          if (name === "corner") grid[r][c] = r < 4 && c < 4 ? 210 : 45;
          if (name === "cross") grid[r][c] = Math.abs(c - 3.5) < 1 || Math.abs(r - 3.5) < 1 ? 220 : 38;
          if (name === "checker") grid[r][c] = ((r + c) % 2) === 0 ? 210 : 35;
        }
      }
      return grid;
    },
    readKernel() {
      const kernel = Array.from({length:3}, () => Array(3).fill(0));
      $$("#kernel-grid input").forEach(input => {
        kernel[Number(input.dataset.row)][Number(input.dataset.col)] = Number(input.value) || 0;
      });
      return kernel;
    },
    convolve(input, kernel) {
      const size = input.length;
      const output = Array.from({length:size}, () => Array(size).fill(0));
      for (let r = 0; r < size; r++) {
        for (let c = 0; c < size; c++) {
          let sum = 0;
          for (let kr = 0; kr < 3; kr++) {
            for (let kc = 0; kc < 3; kc++) {
              const ir = r + kr - 1;
              const ic = c + kc - 1;
              const pixel = (ir >= 0 && ir < size && ic >= 0 && ic < size) ? input[ir][ic] : 0;
              sum += pixel * kernel[kr][kc];
            }
          }
          output[r][c] = sum;
        }
      }
      return output;
    },
    apply(isManual) {
      const input = this.makeInput($("#input-pattern").value);
      const kernel = this.readKernel();
      const rawOutput = this.convolve(input, kernel);
      const flat = rawOutput.flat();
      const absMax = Math.max(...flat.map(Math.abs)) || 1;
      const normalized = rawOutput.map(row => row.map(value => 128 + (value / absMax) * 127));
      this.activeKernel = { input, rawOutput, normalized };
      this.draw(normalized, null);
      const preset = $("#filter-preset").value;
      const feedback = {
        vertical:"Vertical-edge filter highlights left/right transitions.",
        horizontal:"Horizontal-edge filter highlights top/bottom transitions.",
        laplacian:"Laplacian filter responds to rapid changes in several directions.",
        sharpen:"Sharpen filter emphasizes differences between a pixel and neighbors.",
        blur:"Blur filter averages neighboring pixels for a smoother response.",
        custom:"Custom kernel applied. Tune its weights and compare the feature map."
      };
      $("#cnn-feedback").textContent = isManual ? "Convolution applied successfully. " + feedback[preset] : feedback[preset];
      $("#cnn-explanation").textContent = feedback[preset] + " The map is a normalized educational visualization.";
      const low = Math.min(...flat).toFixed(1);
      const high = Math.max(...flat).toFixed(1);
      $("#cnn-range").textContent = `${low} – ${high}`;
    },
    draw(normalized, highlight) {
      const canvas = $("#cnn-canvas");
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0,0,canvas.width,canvas.height);
      ctx.fillStyle = "#0a0f1d";
      ctx.fillRect(0,0,canvas.width,canvas.height);
      const cell = 44;
      const inputX = 38;
      const inputY = 65;
      const outputX = 410;
      const outputY = 65;
      ctx.font = "700 12px Segoe UI";
      ctx.fillStyle = "#96a0b5";
      ctx.fillText("INPUT 8×8", inputX, 45);
      ctx.fillText("FEATURE MAP", outputX, 45);
      this.drawGrid(ctx, this.activeKernel.input, inputX, inputY, cell);
      this.drawGrid(ctx, normalized, outputX, outputY, cell);
      ctx.strokeStyle = "rgba(87,211,255,.18)";
      ctx.setLineDash([5,5]);
      ctx.beginPath(); ctx.moveTo(395,250); ctx.lineTo(410,250); ctx.stroke(); ctx.setLineDash([]);
      if (highlight) {
        ctx.strokeStyle = "#ffc56e";
        ctx.lineWidth = 3;
        ctx.strokeRect(inputX + highlight.c*cell - 2, inputY + highlight.r*cell - 2, cell*3 + 4, cell*3 + 4);
        ctx.strokeRect(outputX + highlight.c*cell - 1, outputY + highlight.r*cell - 1, cell + 2, cell + 2);
      }
    },
    drawGrid(ctx, grid, x, y, cell) {
      grid.forEach((row,r) => row.forEach((value,c) => {
        const clamped = Utils.clamp(value, 0, 255);
        ctx.fillStyle = Utils.hexForValue(clamped);
        ctx.fillRect(x+c*cell, y+r*cell, cell-2, cell-2);
      }));
      ctx.strokeStyle = "rgba(148,163,184,.12)";
      ctx.lineWidth = 1;
      for (let i=0;i<=grid.length;i++) ctx.strokeRect(x, y+i*cell, grid.length*cell, 1);
    },
    animate() {
      if (!this.activeKernel) this.apply();
      if (this.animationFrame) cancelAnimationFrame(this.animationFrame);
      let index = 0;
      const positions = [];
      for(let r=0;r<this.size;r++) for(let c=0;c<this.size;c++) positions.push({r,c});
      const run = () => {
        if (index >= positions.length) {
          this.draw(this.activeKernel.normalized, positions[positions.length-1]);
          $("#cnn-feedback").textContent = "Kernel sweep complete.";
          return;
        }
        this.draw(this.activeKernel.normalized, positions[index]);
        index++;
        this.animationFrame = requestAnimationFrame(run);
      };
      run();
    }
  };

  const SequenceModule = {
    chart: null,
    history: [],
    hiddenStates: [],
    stepIndex: 0,
    init() {
      ["#sequence-noise","#forecast-horizon"].forEach(selector => {
        const input = $(selector);
        Utils.setRangeFill(input);
        input.addEventListener("input", () => {
          Utils.setRangeFill(input);
          if (selector === "#sequence-noise") $("#noise-output").value = `${input.value}%`;
          if (selector === "#forecast-horizon") $("#horizon-output").value = `${input.value} steps`;
        });
      });
      $("#sequence-pattern").addEventListener("change", () => this.run(false));
      $("#run-forecast").addEventListener("click", () => this.run(true));
      $("#step-forecast").addEventListener("click", () => this.step());
      window.addEventListener("resize", () => {
        if (this.chart && typeof this.chart.resize === "function") this.chart.resize();
      });
      this.run(false);
    },
    generate() {
      const type = $("#sequence-pattern").value;
      const noise = Number($("#sequence-noise").value) / 100;
      const horizon = Number($("#forecast-horizon").value);
      const history = [];
      for(let i=0;i<18;i++) {
        let base;
        if(type === "trend") base = 40 + i*1.7;
        else if(type === "sine") base = 58 + Math.sin(i*.65)*18;
        else if(type === "spike") base = i>7&&i<11 ? 82-(i-7)*8 : 48;
        else base = 48 + i*.8 + Math.sin(i*.9)*10;
        const jitter = Math.sin(i*4.17)*noise*15;
        history.push(Math.round((base+jitter)*10)/10);
      }
      let predicted = [];
      let last = history.at(-1);
      let trend = (history.at(-1)-history.at(-6))/6;
      for(let i=1;i<=horizon;i++) {
        const patternBoost = type === "sine" ? Math.sin((i+18)*.65)*7 : type === "spike" ? -i*.5 : 0;
        const value = last + trend*.72 + patternBoost*.25 + Math.sin(i*1.3)*noise*7;
        predicted.push(Math.round(value*10)/10);
        last = value;
      }
      return {history,predicted};
    },
    run(manual) {
      const result = this.generate();
      this.history = result.history;
      this.hiddenStates = this.history.slice(-6).map((value,index) => {
        const previous = index===0 ? 0 : this.hiddenStates[index-1] || 0;
        return Math.tanh(value/100 + previous*.45);
      });
      this.stepIndex = 0;
      this.renderChart(result.history, result.predicted);
      this.renderUnroll(result.history.slice(-6));
      $("#rnn-feedback").textContent = manual ? "Forecast generated with the selected pattern and noise." : "Sequence ready. Adjust controls and run.";
    },
    renderChart(history, predicted) {
      const canvas = $("#sequence-chart");
      const labels = [...history.map((_,i)=>`t-${history.length-i-1}`), ...predicted.map((_,i)=>`t+${i+1}`)];
      const observed = [...history,...Array(predicted.length).fill(null)];
      const prediction = [...Array(history.length-1).fill(null), history.at(-1), ...predicted];
      if (typeof window.Chart === "undefined") {
        this.drawFallbackChart(canvas, history, predicted);
        return;
      }
      if (this.chart) this.chart.destroy();
      const ctx = canvas.getContext("2d");
      this.chart = new Chart(ctx, {
        type:"line",
        data:{labels,datasets:[
          {label:"Observed",data:observed,borderColor:"#70d8ff",backgroundColor:"rgba(112,216,255,.08)",fill:true,tension:.28,borderWidth:2,pointRadius:2,pointHoverRadius:5},
          {label:"Predicted",data:prediction,borderColor:"#9b8cff",backgroundColor:"rgba(155,140,255,.08)",borderDash:[7,5],tension:.28,borderWidth:2,pointRadius:3,pointHoverRadius:5}
        ]},
        options:{
          responsive:true,maintainAspectRatio:false,
          animation:{duration:700},
          interaction:{mode:"index",intersect:false},
          plugins:{legend:{display:true,position:"top",labels:{color:"#96a0b5",boxWidth:10,boxHeight:10,font:{size:10}}},tooltip:{backgroundColor:"#111827",borderColor:"#273147",borderWidth:1,titleColor:"#edf3ff",bodyColor:"#96a0b5"}},
          scales:{
            x:{grid:{color:"rgba(148,163,184,.07)"},ticks:{color:"#718097",maxTicksLimit:12}},
            y:{grid:{color:"rgba(148,163,184,.07)"},ticks:{color:"#718097"},beginAtZero:false}
          }
        }
      });
    },
    drawFallbackChart(canvas, history, predicted) {
      if (this.chart) { this.chart.destroy(); this.chart=null; }
      const ctx = canvas.getContext("2d");
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      canvas.width = rect.width*dpr; canvas.height = rect.height*dpr;
      ctx.scale(dpr,dpr);
      const w=rect.width,h=rect.height,p=32;
      ctx.clearRect(0,0,w,h);
      const all=[...history,...predicted];
      const min=Math.min(...all)-5,max=Math.max(...all)+5;
      const map=(v,i,len)=>({x:p+(i/(len-1))* (w-p*2), y:p+((max-v)/(max-min))* (h-p*2)});
      ctx.font="10px Segoe UI";ctx.fillStyle="#96a0b5";
      ctx.fillText("Observed",p,16);ctx.fillStyle="#70d8ff";ctx.fillRect(p+62,10,10,3);
      ctx.fillStyle="#96a0b5";ctx.fillText("Predicted",p+85,16);ctx.fillStyle="#9b8cff";ctx.fillRect(p+144,10,20,3);
      ctx.strokeStyle="rgba(148,163,184,.12)";
      for(let i=0;i<5;i++){const y=p+i*(h-p*2)/4;ctx.beginPath();ctx.moveTo(p,y);ctx.lineTo(w-p,y);ctx.stroke();}
      ctx.strokeStyle="#70d8ff";ctx.lineWidth=2;ctx.beginPath();
      history.forEach((v,i)=>{const point=map(v,i,history.length+predicted.length);i?ctx.lineTo(point.x,point.y):ctx.moveTo(point.x,point.y);});ctx.stroke();
      ctx.strokeStyle="#9b8cff";ctx.setLineDash([7,5]);ctx.beginPath();
      const combined=[history.at(-1),...predicted];
      combined.forEach((v,i)=>{const point=map(v,history.length-1+i,history.length+predicted.length);i?ctx.lineTo(point.x,point.y):ctx.moveTo(point.x,point.y);});ctx.stroke();ctx.setLineDash([]);
    },
    renderUnroll(values) {
      const track=$("#unroll-track");
      track.innerHTML="";
      values.forEach((value,index)=>{
        if(index>0){
          const arrow=document.createElement("span");arrow.className="unroll-arrow";arrow.textContent="→";track.appendChild(arrow);
        }
        const state=Math.tanh(value/100+(index?this.hiddenStates[index-1]*.45:0));
        const step=document.createElement("div");
        step.className="unroll-step"+(index===this.stepIndex?" active":"");
        step.innerHTML=`<small>xₜ = ${value}</small><strong>hₜ = ${state.toFixed(2)}</strong><div class="bar"><i style="width:${Math.round((state+1)*50)}%"></i></div>`;
        track.appendChild(step);
      });
      $("#step-counter").textContent=`Step ${this.stepIndex} / ${Math.max(values.length-1,0)}`;
    },
    step() {
      const visible=$$(".unroll-step");
      if(!visible.length){this.run(false);return;}
      this.stepIndex=(this.stepIndex+1)%visible.length;
      visible.forEach((step,index)=>step.classList.toggle("active",index===this.stepIndex));
      visible[this.stepIndex].scrollIntoView({behavior:"smooth",block:"nearest",inline:"center"});
      $("#step-counter").textContent=`Step ${this.stepIndex} / ${visible.length-1}`;
      $("#rnn-feedback").textContent=`At step ${this.stepIndex+1}, the RNN combined input xₜ with previous hidden state hₜ₋₁.`;
    }
  };

  const Learning = {
    questions:[
      {question:"What does a CNN filter scan across?",options:["A sequence of words","A local spatial patch","Only the output label"],answer:1,note:"Correct — convolution compares a small patch in the image."},
      {question:"What is pooling mainly used to do?",options:["Reduce spatial resolution","Add more pixels","Remove all features"],answer:0,note:"Correct — pooling summarizes local regions."},
      {question:"What makes an RNN recurrent?",options:["It discards earlier steps","It carries a hidden state forward","It only processes images"],answer:1,note:"Correct — recurrent state carries context across time."}
    ],
    index:0,
    answered:false,
    init() {
      $$(".lesson-toggle").forEach(toggle=>{
        toggle.addEventListener("click",()=>{
          const card=toggle.closest(".lesson-card");
          const open=card.classList.toggle("open");
          toggle.setAttribute("aria-expanded",String(open));
          $("i",toggle).textContent=open?"−":"+";
        });
      });
      $("#next-question").addEventListener("click",()=>{
        this.index=(this.index+1)%this.questions.length;
        this.answered=false;
        $("#next-question").disabled=true;
        this.render();
      });
      this.render();
    },
    render() {
      const item=this.questions[this.index];
      $("#quiz-progress").textContent=`Question ${this.index+1} of ${this.questions.length}`;
      $("#quiz-question").textContent=item.question;
      $("#quiz-feedback").textContent="";
      const options=$("#quiz-options");
      options.innerHTML="";
      item.options.forEach((text,optionIndex)=>{
        const button=document.createElement("button");
        button.className="quiz-option";
        button.textContent=text;
        button.addEventListener("click",()=>this.answer(optionIndex,button));
        options.appendChild(button);
      });
      $("#next-question").textContent=this.index===this.questions.length-1?"Restart quiz":"Next question";
    },
    answer(optionIndex,button) {
      if(this.answered)return;
      this.answered=true;
      const item=this.questions[this.index];
      $$(".quiz-option").forEach((option,index)=>{
        option.disabled=true;
        if(index===item.answer)option.classList.add("correct");
      });
      if(optionIndex!==item.answer)button.classList.add("wrong");
      $("#quiz-feedback").textContent=optionIndex===item.answer?item.note:"Not quite. Review the highlighted answer.";
      $("#next-question").disabled=false;
    }
  };

  document.addEventListener("DOMContentLoaded",()=>{
    Navigation.init();
    Overview.init();
    CNNModule.init();
    SequenceModule.init();
    Learning.init();
  });
})();
