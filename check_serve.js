const http = require('http');
http.get('http://localhost:3000/', (r) => {
  let d = '';
  r.on('data', c => d += c);
  r.on('end', () => {
    console.log('Has navBtn-kiosk:', d.includes('navBtn-kiosk'));
    console.log('Has On-Board Face Scanner Kiosk text in nav:', d.includes('On-Board Face Scanner Kiosk'));
    console.log('Has OWNER ACTIONS:', d.includes('OWNER ACTIONS'));
    console.log('Has Owner Actions:', d.includes('Owner Actions'));
    const ver = d.match(/app\.js\?v=[\w.]+/);
    console.log('Script version:', ver ? ver[0] : 'not found');
  });
});
