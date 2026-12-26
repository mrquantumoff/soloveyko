use gpui_kit::prelude::*;
use gpui_kit::{Context, Entity, Window, div};
use crate::session::Session;
pub struct Karaoke { _s: Entity<Session> }
impl Karaoke { pub fn new(s: Entity<Session>, _: &mut Context<Self>) -> Self { Self { _s: s } } }
impl Render for Karaoke { fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement { div() } }
