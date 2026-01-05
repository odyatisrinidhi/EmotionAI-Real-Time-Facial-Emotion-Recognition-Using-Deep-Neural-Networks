// Setup draw
const video = document.querySelector('.input_video');
const canvas = document.querySelector('.output_canvas');
const ctx = canvas.getContext('2d');
canvas.width = window.innerWidth;
canvas.height = window.innerHeight;

// THREE.js setup
const renderer = new THREE.WebGLRenderer({ canvas, alpha: true });
renderer.setSize(canvas.width, canvas.height);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(70, canvas.width/canvas.height, 0.01, 10);
camera.position.z = 1;

// shapes storage
const shapes = [];

// create cube
function createCube(x, y, color) {
  const geo = new THREE.BoxGeometry(0.1, 0.1, 0.1);
  const mat = new THREE.MeshBasicMaterial({ color });
  const cube = new THREE.Mesh(geo, mat);
  cube.position.set(x, y, 0);
  cube.userData = { pinched: true };
  scene.add(cube);
  shapes.push(cube);
  return cube;
}

function animate() {
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}
animate();

// utility functions
function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}
function midPoint(a, b) {
  return { x: (a.x + b.x)/2, y: (a.y + b.y)/2 };
}
function toThreeCoords(point) {
  return [
    (point.x - 0.5) * 2 * (canvas.width/canvas.height),
    -(point.y - 0.5) * 2
  ];
}

// MediaPipe Hands
const hands = new Hands({ locateFile: f => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${f}` });
hands.setOptions({ maxNumHands:1, minDetectionConfidence:0.7, minTrackingConfidence:0.7 });

hands.onResults(results => {
  ctx.clearRect(0,0,canvas.width,canvas.height);
  ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);
  if (!results.multiHandLandmarks) return;
  
  const land = results.multiHandLandmarks[0];
  const thumb = land[4], index = land[8];
  const pinched = distance(thumb, index) < 0.05;
  const mid = midPoint(thumb, index);
  const [x3, y3] = toThreeCoords(mid);

  // If pinching
  if (pinched) {
    const top = shapes[shapes.length - 1];
    if (!top || !top.userData.pinched) {
      createCube(x3, y3, Math.random() * 0xffffff);
    } else {
      const s = top;
      s.scale.x += 0.01; s.scale.y += 0.01;
      s.position.x = x3;
      s.position.y = y3;
    }
  } else {
    if (shapes.length)
      shapes[shapes.length - 1].userData.pinched = false;
  }

  // check drag deletion
  shapes.forEach((s, i) => {
    const screenX = (s.position.x/2 + 0.5) * canvas.width;
    const screenY = (-s.position.y/2 + 0.5) * canvas.height;
    const trash = document.getElementById('trash').getBoundingClientRect();
    if (screenX > trash.left && screenX < trash.right &&
        screenY > trash.top && screenY < trash.bottom && s.userData.pinched) {
      scene.remove(s);
      shapes.splice(i, 1);
    }
  });
});

// Camera launch
const cameraFeed = new Camera(video, {
  onFrame: async() => await hands.send({ image: video }),
  width: 640, height: 480
});
cameraFeed.start();
