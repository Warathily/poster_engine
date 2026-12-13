'use strict';
const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('posterDesktop',Object.freeze({
  getInfo:()=>ipcRenderer.invoke('poster-desktop:info'),
  chooseOutputFolder:(current)=>ipcRenderer.invoke('poster-desktop:choose-folder',current)
}));
