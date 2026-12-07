"use strict";
// Plain-text terminal model: streaming CR, backspace and common ANSI cursor/erase
// controls. No HTML interpretation and no third-party terminal dependency.
class ConsoleBuffer {
  constructor(){this.clear();}
  clear(){this.lines=[""];this.row=0;this.column=0;this.escape="";}
  write(text){
    for(const char of text){
      if(this.escape){
        this.escape+=char;
        if(this.escape==="\x1b[")continue;
        if(this.escape.startsWith("\x1b[")&&/[@-~]/.test(char)){
          this.control(this.escape.slice(2,-1),char);this.escape="";
        }else if(!this.escape.startsWith("\x1b[")||this.escape.length>80)this.escape="";
        continue;
      }
      if(char==="\x1b"){this.escape=char;continue;}
      if(char==="\r"){this.column=0;continue;}
      if(char==="\n"){this.row++;this.column=0;this.ensure();continue;}
      if(char==="\b"){this.column=Math.max(0,this.column-1);continue;}
      if(char<" "&&char!=="\t")continue;
      const value=char==="\t"?" ".repeat(8-this.column%8):char;
      this.ensure();let line=this.lines[this.row].padEnd(this.column," ");
      this.lines[this.row]=line.slice(0,this.column)+value+line.slice(this.column+value.length);
      this.column+=value.length;
    }
    if(this.lines.length>2000){const count=this.lines.length-2000;this.lines.splice(0,count);this.row=Math.max(0,this.row-count);}
  }
  ensure(){while(this.lines.length<=this.row)this.lines.push("");}
  control(params,code){
    const n=Number(params.split(";")[0])||1;
    if(code==="A")this.row=Math.max(0,this.row-n);
    if(code==="B")this.row=Math.min(1999,this.row+n);
    if(code==="C")this.column=Math.min(10000,this.column+n);
    if(code==="D")this.column=Math.max(0,this.column-n);
    if(code==="G")this.column=Math.max(0,n-1);
    if(code==="H"||code==="f"){const [r,c]=params.split(";").map(Number);this.row=Math.min(1999,Math.max(0,(r||1)-1));this.column=Math.min(10000,Math.max(0,(c||1)-1));}
    this.ensure();
    if(code==="K"){
      const mode=Number(params)||0,line=this.lines[this.row];
      this.lines[this.row]=mode===2?"":mode===1?" ".repeat(this.column+1)+line.slice(this.column+1):line.slice(0,this.column);
    }
    if(code==="J"&&(params==="2"||params==="3"))this.clear();
    // Styling (m) and unsupported escape sequences are intentionally ignored.
  }
  text(){return this.lines.join("\n").slice(-180000);}
}
if(typeof module!=="undefined")module.exports=ConsoleBuffer;
