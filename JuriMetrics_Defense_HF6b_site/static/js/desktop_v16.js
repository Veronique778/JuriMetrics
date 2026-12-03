/* Accessible keyboard navigation: Ctrl/Cmd+K focuses the current search field.
   No remote scripts, user data storage, or invasive global key listeners. */
(()=>{'use strict';
function searchField(){return document.querySelector('#ux-dashboard-q, textarea[name="narrative"], input[name="q"], textarea[name="q"], input[type="search"]');}
document.addEventListener('keydown',event=>{
  if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==='k'){
    const field=searchField();if(field){event.preventDefault();field.focus();if(field.select)field.select();}
  }
});
})();
